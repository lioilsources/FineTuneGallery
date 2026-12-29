package main

import (
	"database/sql"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"
)

// galleryItem is one row of the flat gallery list.
type galleryItem struct {
	ID           string          `json:"id"`
	Sha256       string          `json:"sha256"`
	Idx          int             `json:"idx"`
	NodeID       string          `json:"nodeId"`
	SessionID    string          `json:"sessionId"`
	Prompt       string          `json:"prompt"`
	ModelID      *string         `json:"modelId"`
	LoraName     *string         `json:"loraName"`
	LoraStrength *float64        `json:"loraStrength"`
	StyleID      *string         `json:"styleId"`
	MediumID     *string         `json:"mediumId"`
	PromptSent   *string         `json:"promptSent"`
	Translator   *string         `json:"translator"`
	PoseID       *string         `json:"poseId"`
	IsRepose     bool            `json:"isRepose"`
	Seed         *int64          `json:"seed"`
	Score        int             `json:"score"`
	HasCritique  bool            `json:"hasCritique"`
	Aspects      []string        `json:"aspects"`
	Caption      map[string]bool `json:"caption"`
	CreatedAt    *string         `json:"createdAt"`
	IsImg2img    bool            `json:"isImg2img"`
	Origin       string          `json:"origin"`
	// Lineage over nodes (lineage.go): the root of the parent_id chain, its
	// origin (null when the chain is broken), and whether any upstream node,
	// this one included, is an upload.
	RootNodeID       *string      `json:"rootNodeId"`
	RootOrigin       *string      `json:"rootOrigin"`
	LineageHasUpload bool         `json:"lineageHasUpload"`
	LineageComplete  bool         `json:"lineageComplete"`
	Taxo             *taxoSummary `json:"taxo,omitempty"` // only with FINETUNE_TAXONOMY=1
}

// galleryFilter builds the WHERE clause shared by the list endpoint and
// dataset from-filter. Cursor/limit are handled by the caller.
func galleryFilter(q map[string][]string) (where string, args []any, bad string) {
	get := func(k string) string {
		if v, ok := q[k]; ok && len(v) > 0 {
			return v[0]
		}
		return ""
	}
	conds := []string{"1=1"}
	if v := get("model"); v != "" {
		conds = append(conds, "g.model_id = ?")
		args = append(args, v)
	}
	if v := get("session"); v != "" {
		conds = append(conds, "g.session_id = ?")
		args = append(args, v)
	}
	// session_prefix=showcase/ picks sessions by the start of their title,
	// e.g. the ones curated for the shop window. Compared with substr, not
	// LIKE, so '%' and '_' in a title are plain characters.
	if v := get("session_prefix"); v != "" {
		if len(v) > 200 {
			return "", nil, "session_prefix is limited to 200 bytes"
		}
		conds = append(conds, `g.session_id IN (SELECT id FROM sessions
			WHERE substr(title, 1, length(?)) = ?)`)
		args = append(args, v, v)
	}
	// A lab matrix is 40 styles across N models; without this the only thing
	// separating two rows is a phrase buried in the prompt text.
	if v := get("style"); v != "" {
		conds = append(conds, "g.style_id = ?")
		args = append(args, v)
	}
	// "none" is the control arm of the medium A/B, so it has to be selectable:
	// without it the rows the experiment compares against are unreachable.
	// The row of the lab's prompt file (CSV/YAML) the picture came from.
	if v := get("prompt_body"); v != "" {
		conds = append(conds, "g.prompt_body = ?")
		args = append(args, v)
	}
	if v := get("medium"); v != "" {
		if v == "none" {
			conds = append(conds, "COALESCE(g.medium_id, '') = ''")
		} else {
			conds = append(conds, "g.medium_id = ?")
			args = append(args, v)
		}
	}
	// "none" is raw prose — the control arm of the translation A/B.
	if v := get("translator"); v != "" {
		if v == "none" {
			conds = append(conds, "COALESCE(g.translator, '') = ''")
		} else {
			conds = append(conds, "g.translator = ?")
			args = append(args, v)
		}
	}
	if v := get("lora"); v != "" {
		if v == "none" {
			conds = append(conds, "g.lora_name IS NULL")
		} else {
			conds = append(conds, "g.lora_name = ?")
			args = append(args, v)
		}
	}
	// Strength is matched on the same two-decimal rendering the eval harness
	// groups by, so a row there maps back to exactly its own images.
	if v := get("lora_strength"); v != "" {
		conds = append(conds, "printf('%.2f', g.lora_strength) = ?")
		args = append(args, v)
	}
	if v := get("pose"); v != "" {
		if v == "none" {
			conds = append(conds, "COALESCE(g.pose_id, '') = ''")
		} else {
			conds = append(conds, "g.pose_id = ?")
			args = append(args, v)
		}
	}
	if v := get("aspect"); v != "" {
		conds = append(conds, `EXISTS (SELECT 1 FROM image_aspects ia
			JOIN aspects a ON a.id = ia.aspect_id
			WHERE ia.image_id = g.id AND a.name = ?)`)
		args = append(args, v)
	}
	if v := get("score"); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < -1 || n > 1 {
			return "", nil, "score must be -1|0|1"
		}
		conds = append(conds, "g.score = ?")
		args = append(args, n)
	}
	if get("unrated") == "1" {
		conds = append(conds, "g.score = 0 AND g.critique = ''")
	}
	if get("has_critique") == "1" {
		conds = append(conds, "g.critique != ''")
	}
	if v := get("captioned"); v == "0" || v == "1" {
		op := "EXISTS"
		if v == "0" {
			op = "NOT EXISTS"
		}
		conds = append(conds, op+" (SELECT 1 FROM captions c WHERE c.image_id = g.id)")
	}
	if v := get("criterion"); v != "" {
		name, val, ok := strings.Cut(v, ":")
		if !ok || !slices.Contains(kCriteria, name) || (val != "1" && val != "-1" && val != "none") {
			return "", nil, "criterion must be <name>:<1|-1|none>"
		}
		if val == "none" {
			// The eval harness's rating queue: images this criterion can be
			// judged on but nobody has judged yet. Without the eligibility
			// clause this would return the whole corpus, most of which the
			// criterion cannot apply to.
			elig := "1=1"
			if c, ok := criterionEligible[name]; ok {
				elig = c
			}
			conds = append(conds, elig+` AND NOT EXISTS (SELECT 1 FROM image_criteria ic
				WHERE ic.image_id = g.id AND ic.criterion = ?)`)
			args = append(args, name)
		} else {
			conds = append(conds, `EXISTS (SELECT 1 FROM image_criteria ic
				WHERE ic.image_id = g.id AND ic.criterion = ? AND ic.score = ?)`)
			args = append(args, name, val)
		}
	}
	if v := get("judge"); v != "" {
		name, val, ok := strings.Cut(v, ":")
		if !ok || !slices.Contains(kCriteria, name) || (val != "disagree" && val != "unrated") {
			return "", nil, "judge must be <criterion>:<disagree|unrated>"
		}
		if judgeFilterVersion == "" {
			return "", nil, "judge filter: " + ErrJudgeDisabled.Error()
		}
		if val == "disagree" {
			// The human said one thing, the judge the other — the labels the
			// next prompt version is written from.
			conds = append(conds, `EXISTS (SELECT 1 FROM criteria_judgments cj
				JOIN image_criteria ic ON ic.image_id = cj.image_id AND ic.criterion = cj.criterion
				WHERE cj.image_id = g.id AND cj.criterion = ? AND cj.judge = ?
				  AND cj.verdict != 0 AND cj.verdict != ic.score)`)
			args = append(args, name, judgeFilterVersion)
		} else {
			// Judged, not yet rated by a human: the calibration queue. It does
			// not look at the verdict, so the judge cannot steer which images
			// the human labels (see the README on the selection trap).
			conds = append(conds, `EXISTS (SELECT 1 FROM criteria_judgments cj
				WHERE cj.image_id = g.id AND cj.criterion = ? AND cj.judge = ?)
				AND NOT EXISTS (SELECT 1 FROM image_criteria ic
				WHERE ic.image_id = g.id AND ic.criterion = ?)`)
			args = append(args, name, judgeFilterVersion, name)
		}
	}
	// lineage=text: nothing uploaded anywhere upstream, and the whole chain is
	// in the gallery — the gate for "made from text only".
	switch get("lineage") {
	case "":
	case "text":
		conds = append(conds, lineageTextCond())
	case "upload":
		conds = append(conds, lineageUploadCond())
	default:
		return "", nil, "lineage must be text|upload"
	}
	if v := get("from"); v != "" {
		conds = append(conds, "g.created_at >= ?")
		args = append(args, v)
	}
	if v := get("to"); v != "" {
		conds = append(conds, "g.created_at <= ?")
		args = append(args, v)
	}
	if conds, args, bad = styleFacetFilter(get, conds, args); bad != "" {
		return "", nil, bad
	}
	if conds, args, bad = promptFilter(get, conds, args); bad != "" {
		return "", nil, bad
	}
	conds, args, bad = taxoFilter(get, conds, args)
	if bad != "" {
		return "", nil, bad
	}
	return strings.Join(conds, " AND "), args, ""
}

// imagesListSQL is the list query for a WHERE clause from galleryFilter (plus
// the cursor condition). It reads gallery_recent, not gallery, so the
// created_at index drives the walk and LIMIT stops it early (migV8).
func imagesListSQL(where string) string {
	return `
		SELECT g.id, g.sha256, g.idx, g.node_id, g.session_id, g.prompt,
		       g.model_id, g.lora_name, g.lora_strength, g.style_id, g.medium_id,
		       g.prompt_sent, g.translator,
		       g.pose_id, g.is_repose, g.seed, g.score,
		       g.critique != '', g.created_at, g.parent_id IS NOT NULL, g.origin
		FROM gallery_recent g
		WHERE ` + where + `
		ORDER BY COALESCE(g.created_at,'') DESC, g.id DESC
		LIMIT ?`
}

// GET /api/images
func (s *server) handleImagesList(w http.ResponseWriter, r *http.Request) {
	q := r.URL.Query()
	where, args, bad := galleryFilter(q)
	if bad != "" {
		writeErr(w, http.StatusBadRequest, bad)
		return
	}

	limit := 60
	if v := q.Get("limit"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 && n <= 200 {
			limit = n
		}
	}

	// Keyset cursor over (COALESCE(created_at,''), id) descending.
	cursorCond := ""
	if c := q.Get("cursor"); c != "" {
		raw, err := base64.URLEncoding.DecodeString(c)
		parts := strings.SplitN(string(raw), "|", 2)
		if err != nil || len(parts) != 2 {
			writeErr(w, http.StatusBadRequest, "invalid cursor")
			return
		}
		// The first term is implied by the row value; spelled out, it lets
		// the created_at index seek to the cursor instead of walking to it.
		cursorCond = " AND COALESCE(g.created_at,'') <= ? AND (COALESCE(g.created_at,''), g.id) < (?, ?)"
		args = append(args, parts[0], parts[0], parts[1])
	}

	rows, err := s.db.Query(imagesListSQL(where+cursorCond), append(args, limit+1)...)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rows.Close()

	items := []*galleryItem{}
	for rows.Next() {
		it := &galleryItem{Aspects: []string{}, Caption: map[string]bool{}}
		if err := rows.Scan(&it.ID, &it.Sha256, &it.Idx, &it.NodeID, &it.SessionID,
			&it.Prompt, &it.ModelID, &it.LoraName, &it.LoraStrength, &it.StyleID,
			&it.MediumID, &it.PromptSent, &it.Translator, &it.PoseID, &it.IsRepose, &it.Seed,
			&it.Score, &it.HasCritique, &it.CreatedAt, &it.IsImg2img, &it.Origin); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		items = append(items, it)
	}
	var nextCursor *string
	if len(items) > limit {
		last := items[limit-1]
		created := ""
		if last.CreatedAt != nil {
			created = *last.CreatedAt
		}
		c := base64.URLEncoding.EncodeToString([]byte(created + "|" + last.ID))
		nextCursor = &c
		items = items[:limit]
	}

	if err := s.decorateItems(items); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"items": items, "nextCursor": nextCursor})
}

// decorateItems fills per-item aspects and caption-kind flags in two grouped
// queries (instead of 2N point lookups).
func (s *server) decorateItems(items []*galleryItem) error {
	if len(items) == 0 {
		return nil
	}
	byID := map[string]*galleryItem{}
	ph := make([]string, len(items))
	ids := make([]any, len(items))
	for i, it := range items {
		byID[it.ID] = it
		ph[i] = "?"
		ids[i] = it.ID
	}
	in := "(" + strings.Join(ph, ",") + ")"

	rows, err := s.db.Query(`
		SELECT ia.image_id, a.name FROM image_aspects ia
		JOIN aspects a ON a.id = ia.aspect_id
		WHERE ia.image_id IN `+in+` ORDER BY a.id`, ids...)
	if err != nil {
		return err
	}
	for rows.Next() {
		var id, name string
		if err := rows.Scan(&id, &name); err != nil {
			rows.Close()
			return err
		}
		byID[id].Aspects = append(byID[id].Aspects, name)
	}
	rows.Close()

	rows, err = s.db.Query(
		"SELECT image_id, kind FROM captions WHERE image_id IN "+in, ids...)
	if err != nil {
		return err
	}
	for rows.Next() {
		var id, kind string
		if err := rows.Scan(&id, &kind); err != nil {
			rows.Close()
			return err
		}
		byID[id].Caption[kind] = true
	}
	rows.Close()

	nodeIDs := make([]string, 0, len(items))
	for _, it := range items {
		nodeIDs = append(nodeIDs, it.NodeID)
	}
	lin, err := lineages(s.db, nodeIDs)
	if err != nil {
		return err
	}
	for _, it := range items {
		li := lin[it.NodeID]
		it.RootNodeID, it.RootOrigin = li.RootNodeID, li.RootOrigin
		it.LineageHasUpload, it.LineageComplete = li.HasUpload, li.Complete
	}

	if taxoEnabled {
		for id, sm := range s.taxoSummaries(ids2strings(ids)) {
			byID[id].Taxo = sm
		}
	}
	return nil
}

func ids2strings(ids []any) []string {
	out := make([]string, len(ids))
	for i, v := range ids {
		out[i] = v.(string)
	}
	return out
}

// GET /api/images/{id}
func (s *server) handleImageDetail(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	shared, bad := sharedRequested(r)
	if bad != "" {
		writeErr(w, http.StatusBadRequest, bad)
		return
	}
	// The shared view (view=shared or public mode) shows only what the list
	// would: safe and not unsure. Anything else is not found, not forbidden,
	// so the answer does not confirm that the id exists.
	if shared && !imageShared(s.db, id) {
		writeErr(w, http.StatusNotFound, "image not found")
		return
	}
	it := &galleryItem{Aspects: []string{}, Caption: map[string]bool{}}
	var width, height *int64
	err := s.db.QueryRow(`
		SELECT g.id, g.sha256, g.idx, g.node_id, g.session_id, g.prompt,
		       g.model_id, g.lora_name, g.lora_strength, g.style_id, g.medium_id,
		       g.prompt_sent, g.translator,
		       g.pose_id, g.is_repose, g.seed, g.score,
		       g.critique != '', g.created_at, g.parent_id IS NOT NULL, g.origin,
		       b.width, b.height
		FROM gallery g LEFT JOIN blobs b ON b.sha256 = g.sha256
		WHERE g.id = ?`, id).Scan(
		&it.ID, &it.Sha256, &it.Idx, &it.NodeID, &it.SessionID, &it.Prompt,
		&it.ModelID, &it.LoraName, &it.LoraStrength, &it.StyleID, &it.MediumID,
		&it.PromptSent, &it.Translator,
		&it.PoseID, &it.IsRepose, &it.Seed, &it.Score,
		&it.HasCritique, &it.CreatedAt, &it.IsImg2img, &it.Origin, &width, &height)
	if err == sql.ErrNoRows {
		writeErr(w, http.StatusNotFound, "image not found")
		return
	}
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	if err := s.decorateItems([]*galleryItem{it}); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}

	// Full node row.
	node := map[string]any{}
	{
		var (
			prompt, origin                    string
			modelID, lora, styleID, poseID    *string
			negative, prefix                  *string
			body, bodyText                    *string
			samplerName, scheduler, createdAt *string
			seed, nw, nh, steps               *int64
			cfg, denoise, loraStrength        *float64
			isRepose                          bool
		)
		err := s.db.QueryRow(`
			SELECT prompt, origin, model_id, lora_name, lora_strength, style_id,
			       pose_id, is_repose, negative_prompt,
			       positive_prefix, sampler_name, scheduler, created_at,
			       seed, width, height, steps, cfg, denoise,
			       prompt_body, prompt_body_text
			FROM nodes WHERE id = ?`, it.NodeID).Scan(
			&prompt, &origin, &modelID, &lora, &loraStrength, &styleID,
			&poseID, &isRepose, &negative,
			&prefix, &samplerName, &scheduler, &createdAt,
			&seed, &nw, &nh, &steps, &cfg, &denoise,
			&body, &bodyText)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		node = map[string]any{
			"prompt": prompt, "origin": origin, "modelId": modelID,
			"loraName": lora, "loraStrength": loraStrength, "styleId": styleID,
			"poseId": poseID, "isRepose": isRepose, "negativePrompt": negative,
			"positivePrefix": prefix, "samplerName": samplerName,
			"scheduler": scheduler, "createdAt": createdAt, "seed": seed,
			"width": nw, "height": nh, "steps": steps, "cfg": cfg,
			"denoise": denoise, "promptBody": body, "promptBodyText": bodyText,
		}
	}

	// Rating.
	rating := map[string]any{"score": 0, "critique": ""}
	{
		var score int
		var critique string
		err := s.db.QueryRow("SELECT score, critique FROM ratings WHERE image_id = ?", id).
			Scan(&score, &critique)
		if err == nil {
			rating["score"], rating["critique"] = score, critique
		} else if err != sql.ErrNoRows {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
	}

	// Criteria.
	criteria := map[string]int{}
	{
		rows, err := s.db.Query("SELECT criterion, score FROM image_criteria WHERE image_id = ?", id)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		for rows.Next() {
			var c string
			var sc int
			if err := rows.Scan(&c, &sc); err != nil {
				rows.Close()
				writeErr(w, http.StatusInternalServerError, err.Error())
				return
			}
			criteria[c] = sc
		}
		rows.Close()
	}

	// The judge's verdicts — only where the human has already rated (blind
	// rater, see visibleJudgments). judgedHidden says a verdict exists without
	// saying what it is, so the UI can skip offering to judge again.
	judgments, err := s.visibleJudgments(id, criteria)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	judgedHidden := []string{}
	if s.judge != nil {
		if rows, err := s.db.Query(`SELECT criterion FROM criteria_judgments
			WHERE image_id = ? AND judge = ? ORDER BY criterion`, id, s.judge.Version()); err == nil {
			for rows.Next() {
				var c string
				if rows.Scan(&c) == nil {
					if _, shown := judgments[c]; !shown {
						judgedHidden = append(judgedHidden, c)
					}
				}
			}
			rows.Close()
		}
	}

	// Aspect ids (the list view carries names; detail edits by id).
	aspectIDs := []int{}
	{
		rows, err := s.db.Query("SELECT aspect_id FROM image_aspects WHERE image_id = ? ORDER BY aspect_id", id)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		for rows.Next() {
			var a int
			if err := rows.Scan(&a); err != nil {
				rows.Close()
				writeErr(w, http.StatusInternalServerError, err.Error())
				return
			}
			aspectIDs = append(aspectIDs, a)
		}
		rows.Close()
	}

	// Caption layers.
	captions := map[string]any{"auto": nil, "human": nil, "refined": nil}
	{
		rows, err := s.db.Query("SELECT kind, text, tagger FROM captions WHERE image_id = ?", id)
		if err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		for rows.Next() {
			var kind, text string
			var tagger *string
			if err := rows.Scan(&kind, &text, &tagger); err != nil {
				rows.Close()
				writeErr(w, http.StatusInternalServerError, err.Error())
				return
			}
			entry := map[string]any{"text": text}
			if tagger != nil {
				entry["tagger"] = *tagger
			}
			captions[kind] = entry
		}
		rows.Close()
	}

	// Parent chain: nearest-first, following parent_id/source_image_id to root.
	type chainEntry struct {
		NodeID  string `json:"nodeId"`
		ImageID string `json:"imageId"`
		Sha256  string `json:"sha256"`
		Prompt  string `json:"prompt"`
		Origin  string `json:"origin"`
	}
	chain := []chainEntry{}
	nodeID := it.NodeID
	for range 50 {
		var parentID, sourceImageID *string
		if err := s.db.QueryRow("SELECT parent_id, source_image_id FROM nodes WHERE id = ?", nodeID).
			Scan(&parentID, &sourceImageID); err != nil {
			break
		}
		if parentID == nil {
			break
		}
		var e chainEntry
		if sourceImageID != nil {
			// Prefer the exact source image; fall back to the parent's first image.
			err = s.db.QueryRow(`
				SELECT i.id, i.sha256, n.id, n.prompt, n.origin FROM images i
				JOIN nodes n ON n.id = i.node_id
				WHERE i.id = ? AND i.blob_present = 1`, *sourceImageID).
				Scan(&e.ImageID, &e.Sha256, &e.NodeID, &e.Prompt, &e.Origin)
		} else {
			err = sql.ErrNoRows
		}
		if err != nil {
			err = s.db.QueryRow(`
				SELECT i.id, i.sha256, n.id, n.prompt, n.origin FROM images i
				JOIN nodes n ON n.id = i.node_id
				WHERE n.id = ? AND i.blob_present = 1
				ORDER BY i.idx LIMIT 1`, *parentID).
				Scan(&e.ImageID, &e.Sha256, &e.NodeID, &e.Prompt, &e.Origin)
		}
		if err != nil {
			break
		}
		// In the shared view the chain stops at the first ancestor the
		// shared list would not show; its prompt and hash stay private.
		if shared && !imageShared(s.db, e.ImageID) {
			break
		}
		chain = append(chain, e)
		nodeID = *parentID
	}

	image := map[string]any{}
	b, _ := json.Marshal(it)
	json.Unmarshal(b, &image)
	image["width"], image["height"] = width, height

	writeJSON(w, http.StatusOK, map[string]any{
		"image":        image,
		"node":         node,
		"rating":       rating,
		"criteria":     criteria,
		"judgments":    judgments,
		"judgedHidden": judgedHidden,
		"aspects":      aspectIDs,
		"captions":     captions,
		"parentChain":  chain,
	})
}

// PUT /api/images/{id}/rating
func (s *server) handleRatingPut(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var body struct {
		Score    int    `json:"score"`
		Critique string `json:"critique"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	if body.Score < -1 || body.Score > 1 {
		writeErr(w, http.StatusBadRequest, "score must be -1|0|1")
		return
	}
	if !s.imageExists(w, id) {
		return
	}
	_, err := s.db.Exec(`
		INSERT INTO ratings (image_id, score, critique, updated_at)
		VALUES (?, ?, ?, datetime('now'))
		ON CONFLICT(image_id) DO UPDATE SET
		  score = excluded.score, critique = excluded.critique,
		  updated_at = datetime('now')`, id, body.Score, body.Critique)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// PUT /api/images/{id}/aspects
func (s *server) handleAspectsPut(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var body struct {
		AspectIDs []int `json:"aspectIds"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	if !s.imageExists(w, id) {
		return
	}
	tx, err := s.db.Begin()
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer tx.Rollback()
	if _, err := tx.Exec("DELETE FROM image_aspects WHERE image_id = ?", id); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	for _, a := range body.AspectIDs {
		if _, err := tx.Exec(
			"INSERT OR IGNORE INTO image_aspects (image_id, aspect_id) VALUES (?, ?)", id, a); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
	}
	if err := tx.Commit(); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// PUT /api/images/{id}/criteria
func (s *server) handleCriteriaPut(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var body struct {
		Criterion string `json:"criterion"`
		Score     int    `json:"score"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	if !slices.Contains(kCriteria, body.Criterion) {
		writeErr(w, http.StatusBadRequest, "unknown criterion")
		return
	}
	if body.Score < -1 || body.Score > 1 {
		writeErr(w, http.StatusBadRequest, "score must be -1|0|1")
		return
	}
	if !s.imageExists(w, id) {
		return
	}
	var err error
	if body.Score == 0 {
		_, err = s.db.Exec(
			"DELETE FROM image_criteria WHERE image_id = ? AND criterion = ?", id, body.Criterion)
	} else {
		_, err = s.db.Exec(`
			INSERT INTO image_criteria (image_id, criterion, score) VALUES (?, ?, ?)
			ON CONFLICT(image_id, criterion) DO UPDATE SET score = excluded.score`,
			id, body.Criterion, body.Score)
	}
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// PUT /api/images/{id}/caption — human layer; empty text deletes it.
func (s *server) handleCaptionPut(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var body struct {
		Text string `json:"text"`
	}
	if !readJSON(w, r, &body) {
		return
	}
	if !s.imageExists(w, id) {
		return
	}
	var err error
	if strings.TrimSpace(body.Text) == "" {
		_, err = s.db.Exec("DELETE FROM captions WHERE image_id = ? AND kind = 'human'", id)
	} else {
		_, err = s.db.Exec(`
			INSERT INTO captions (image_id, kind, text, updated_at)
			VALUES (?, 'human', ?, datetime('now'))
			ON CONFLICT(image_id, kind) DO UPDATE SET
			  text = excluded.text, updated_at = datetime('now')`, id, body.Text)
	}
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

// POST /api/images/{id}/autocaption
func (s *server) handleAutocaption(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if !s.imageExists(w, id) {
		return
	}
	s.captioner.Enqueue(id)
	w.WriteHeader(http.StatusAccepted)
}

// GET/POST /api/aspects
func (s *server) handleAspects(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodPost {
		var body struct {
			Name        string `json:"name"`
			TriggerWord string `json:"triggerWord"`
		}
		if !readJSON(w, r, &body) {
			return
		}
		body.Name = strings.TrimSpace(strings.ToLower(body.Name))
		if body.Name == "" {
			writeErr(w, http.StatusBadRequest, "name required")
			return
		}
		res, err := s.db.Exec(
			"INSERT INTO aspects (name, trigger_word) VALUES (?, ?)", body.Name, body.TriggerWord)
		if err != nil {
			writeErr(w, http.StatusConflict, "aspect exists or invalid: "+err.Error())
			return
		}
		id, _ := res.LastInsertId()
		writeJSON(w, http.StatusCreated, map[string]any{
			"id": id, "name": body.Name, "triggerWord": body.TriggerWord, "builtin": false,
		})
		return
	}
	rows, err := s.db.Query("SELECT id, name, trigger_word, builtin FROM aspects ORDER BY id")
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rows.Close()
	out := []map[string]any{}
	for rows.Next() {
		var id int
		var name, trigger string
		var builtin bool
		if err := rows.Scan(&id, &name, &trigger, &builtin); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		out = append(out, map[string]any{
			"id": id, "name": name, "triggerWord": trigger, "builtin": builtin,
		})
	}
	writeJSON(w, http.StatusOK, out)
}

// GET /api/sessions
func (s *server) handleSessions(w http.ResponseWriter, r *http.Request) {
	shared, bad := sharedRequested(r)
	if bad != "" {
		writeErr(w, http.StatusBadRequest, bad)
		return
	}
	q := `
		SELECT s.id, s.title, s.model_id, s.last_ingested_at,
		       (SELECT COUNT(*) FROM images i JOIN nodes n ON n.id = i.node_id
		        WHERE n.session_id = s.id AND i.blob_present = 1)
		FROM sessions s ORDER BY s.last_ingested_at DESC`
	if shared {
		// Only sessions with at least one shared image, counted as the
		// shared list counts them; the title of any other stays private.
		q = `
		SELECT * FROM (
		  SELECT s.id, s.title, s.model_id, s.last_ingested_at,
		         (SELECT COUNT(*) FROM gallery g JOIN image_temperature it ON it.image_id = g.id
		          WHERE g.session_id = s.id AND it.band = 'safe' AND it.unsure = 0) AS n
		  FROM sessions s ORDER BY s.last_ingested_at DESC)
		WHERE n > 0`
	}
	rows, err := s.db.Query(q)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	defer rows.Close()
	out := []map[string]any{}
	for rows.Next() {
		var id, title, modelID, last string
		var count int
		if err := rows.Scan(&id, &title, &modelID, &last, &count); err != nil {
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		out = append(out, map[string]any{
			"id": id, "title": title, "modelId": modelID,
			"lastIngestedAt": last, "imageCount": count,
		})
	}
	writeJSON(w, http.StatusOK, out)
}

// DELETE /api/sessions/{id}
//
// The one operation the gallery was missing: an ingest that should not have
// happened had no way back. Nodes, images, ratings, aspects, criteria and
// captions go with the session (ON DELETE CASCADE); blobs are shared by
// content hash, so a PNG is only removed once nothing else points at it.
//
// Images already frozen into a dataset are refused rather than cascaded:
// dataset_items is the record of what a LoRA was trained on, and deleting a
// session must not quietly rewrite that history.
func (s *server) handleSessionDelete(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var inDataset int
	if err := s.db.QueryRow(`
		SELECT COUNT(*) FROM dataset_items di
		JOIN images i ON i.id = di.image_id
		JOIN nodes n ON n.id = i.node_id
		WHERE n.session_id = ?`, id).Scan(&inDataset); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	if inDataset > 0 {
		writeErr(w, http.StatusConflict, fmt.Sprintf(
			"%d images of this session are in a dataset — remove them there first",
			inDataset))
		return
	}

	// Hashes this session references; those left unreferenced afterwards are
	// the ones whose files can go.
	rows, err := s.db.Query(`
		SELECT DISTINCT i.sha256 FROM images i
		JOIN nodes n ON n.id = i.node_id WHERE n.session_id = ?`, id)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	var shas []string
	for rows.Next() {
		var sha string
		if err := rows.Scan(&sha); err == nil {
			shas = append(shas, sha)
		}
	}
	rows.Close()

	res, err := s.db.Exec(`DELETE FROM sessions WHERE id = ?`, id)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	if n, _ := res.RowsAffected(); n == 0 {
		writeErr(w, http.StatusNotFound, "no such session")
		return
	}

	freed := 0
	for _, sha := range shas {
		var still int
		if err := s.db.QueryRow(
			`SELECT COUNT(*) FROM images WHERE sha256 = ?`, sha).Scan(&still); err != nil || still > 0 {
			continue
		}
		if _, err := s.db.Exec(`DELETE FROM blobs WHERE sha256 = ?`, sha); err != nil {
			continue
		}
		_ = os.Remove(s.blobPath(sha))
		_ = os.Remove(s.thumbPath(sha))
		freed++
	}
	log.Printf("sessions: deleted %s (%d images, %d blobs freed)", id, len(shas), freed)
	writeJSON(w, http.StatusOK, map[string]any{
		"deleted": id, "images": len(shas), "blobsFreed": freed,
	})
}

// GET /api/stats
func (s *server) handleStats(w http.ResponseWriter, r *http.Request) {
	stats := map[string]any{}
	var total, unrated, liked, disliked int
	err := s.db.QueryRow("SELECT COUNT(*) FROM gallery").Scan(&total)
	if err == nil {
		err = s.db.QueryRow("SELECT COUNT(*) FROM gallery WHERE score = 0 AND critique = ''").Scan(&unrated)
	}
	if err == nil {
		err = s.db.QueryRow("SELECT COUNT(*) FROM gallery WHERE score = 1").Scan(&liked)
	}
	if err == nil {
		err = s.db.QueryRow("SELECT COUNT(*) FROM gallery WHERE score = -1").Scan(&disliked)
	}
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	stats["total"], stats["unrated"], stats["liked"], stats["disliked"] = total, unrated, liked, disliked

	byAspect := []map[string]any{}
	rows, err := s.db.Query(`
		SELECT a.name,
		       COUNT(ia.image_id),
		       COALESCE(SUM(CASE WHEN g.score = 1 THEN 1 ELSE 0 END), 0)
		FROM aspects a
		LEFT JOIN image_aspects ia ON ia.aspect_id = a.id
		LEFT JOIN gallery g ON g.id = ia.image_id
		GROUP BY a.id ORDER BY a.id`)
	if err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return
	}
	for rows.Next() {
		var name string
		var t, l int
		if err := rows.Scan(&name, &t, &l); err != nil {
			rows.Close()
			writeErr(w, http.StatusInternalServerError, err.Error())
			return
		}
		byAspect = append(byAspect, map[string]any{"name": name, "total": t, "liked": l})
	}
	rows.Close()
	stats["byAspect"] = byAspect

	// Model × criterion used to be tallied here. It now lives in /api/eval,
	// which reports the same numbers with sample size and a confidence
	// interval — computing a second, weaker copy here would only invite the
	// two to disagree.
	writeJSON(w, http.StatusOK, stats)
}

func (s *server) imageExists(w http.ResponseWriter, id string) bool {
	var ok bool
	if err := s.db.QueryRow("SELECT EXISTS(SELECT 1 FROM images WHERE id = ?)", id).Scan(&ok); err != nil {
		writeErr(w, http.StatusInternalServerError, err.Error())
		return false
	}
	if !ok {
		writeErr(w, http.StatusNotFound, "image not found")
	}
	return ok
}
