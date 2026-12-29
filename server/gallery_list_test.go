package main

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"testing"
	"time"
)

// galleryV7View is the gallery view as migV7 left it: the reference the
// rewritten list (gallery_recent, migV8) must agree with row for row.
const galleryV7View = `
CREATE VIEW gallery_v7 AS
SELECT i.id, i.sha256, i.idx, i.node_id, n.session_id, n.prompt,
       n.prompt_sent, n.translator, n.prompt_body,
       n.positive_prefix, n.model_id, n.lora_name, n.lora_strength,
       n.style_id, n.medium_id, n.pose_id, n.is_repose, n.seed,
       n.created_at, n.parent_id, n.source_image_id, n.origin,
       COALESCE(r.score, 0)     AS score,
       COALESCE(r.critique, '') AS critique
FROM images i
JOIN nodes n ON n.id = i.node_id
LEFT JOIN ratings r ON r.image_id = i.id
WHERE i.blob_present = 1
  AND NOT EXISTS (SELECT 1 FROM taxonomy_blocks tb
                  JOIN images bi ON bi.id = tb.image_id
                  WHERE bi.sha256 = i.sha256);`

// seedGalleryList fills the db with rows that stress the ordering: NULL and
// duplicate created_at, several images per node, absent blobs, ratings and a
// block that hides a second image through its sha256.
func seedGalleryList(t *testing.T, s *server) {
	t.Helper()
	tx, err := s.db.Begin()
	if err != nil {
		t.Fatal(err)
	}
	exec := func(q string, args ...any) {
		if _, err := tx.Exec(q, args...); err != nil {
			tx.Rollback()
			t.Fatalf("%s: %v", q, err)
		}
	}
	for _, sid := range []string{"s1", "s2", "s3"} {
		exec(`INSERT INTO sessions (id, title, model_id) VALUES (?, ?, 'pony')`, sid, "title "+sid)
	}
	models := []any{"pony", "juggernaut-xl", nil, "sdxl-base"}
	styles := []any{nil, "ukiyoe", "noir"}
	for n := 0; n < 400; n++ {
		var created any
		switch {
		case n%17 == 0:
			created = nil // NULL sorts as '' — last in the list
		case n%5 == 0:
			created = "2026-03-01T10:00:00Z" // a big tie on created_at
		default:
			created = fmt.Sprintf("2026-%02d-%02dT%02d:%02d:00Z", 1+n%12, 1+n%28, n%24, n%60)
		}
		nid := fmt.Sprintf("n%03d", n)
		exec(`INSERT INTO nodes (id, session_id, prompt, model_id, style_id, created_at)
			VALUES (?, ?, 'p', ?, ?, ?)`,
			nid, fmt.Sprintf("s%d", 1+n%3), models[n%len(models)], styles[n%len(styles)], created)
		for k := 0; k < 1+n%3; k++ {
			// Image ids deliberately not in node order, so the id tie-break
			// crosses nodes that share a created_at.
			iid := fmt.Sprintf("i%03d-%d", (n*37)%400, k)
			sha := fmt.Sprintf("%064d", n*10+k)
			if n == 123 && k == 0 {
				sha = fmt.Sprintf("%064d", 77*10) // same blob as n077/0, blocked below
			}
			present := 1
			if (n+k)%11 == 0 {
				present = 0
			}
			exec(`INSERT INTO images (id, node_id, idx, sha256, size, blob_present)
				VALUES (?, ?, ?, ?, 1, ?)`, iid, nid, k, sha, present)
			if (n+k)%4 == 0 {
				exec(`INSERT INTO ratings (image_id, score, critique) VALUES (?, ?, ?)`,
					iid, (n+k)%3-1, strings.Repeat("x", (n+k)%2))
			}
		}
	}
	exec(`INSERT INTO taxonomy_blocks (image_id, state, reason) VALUES (?, 'block', 't')`,
		fmt.Sprintf("i%03d-0", (77*37)%400))
	exec(`INSERT INTO taxonomy_blocks (image_id, state, reason) VALUES (?, 'quarantine', 't')`,
		fmt.Sprintf("i%03d-1", (200*37)%400))
	exec(galleryV7View)
	if err := tx.Commit(); err != nil {
		t.Fatal(err)
	}
}

// referencePage is the list query exactly as it was before migV8.
func referencePage(t *testing.T, s *server, q url.Values, limit int, cursor string) ([]string, *string) {
	t.Helper()
	where, args, bad := galleryFilter(q)
	if bad != "" {
		t.Fatal(bad)
	}
	cursorCond := ""
	if cursor != "" {
		raw, _ := base64.URLEncoding.DecodeString(cursor)
		parts := strings.SplitN(string(raw), "|", 2)
		cursorCond = " AND (COALESCE(g.created_at,''), g.id) < (?, ?)"
		args = append(args, parts[0], parts[1])
	}
	rows, err := s.db.Query(`
		SELECT g.id, g.created_at FROM gallery_v7 g
		WHERE `+where+cursorCond+`
		ORDER BY COALESCE(g.created_at,'') DESC, g.id DESC
		LIMIT ?`, append(args, limit+1)...)
	if err != nil {
		t.Fatal(err)
	}
	defer rows.Close()
	var ids []string
	var created []*string
	for rows.Next() {
		var id string
		var c *string
		if err := rows.Scan(&id, &c); err != nil {
			t.Fatal(err)
		}
		ids = append(ids, id)
		created = append(created, c)
	}
	var next *string
	if len(ids) > limit {
		c := ""
		if created[limit-1] != nil {
			c = *created[limit-1]
		}
		enc := base64.URLEncoding.EncodeToString([]byte(c + "|" + ids[limit-1]))
		next = &enc
		ids = ids[:limit]
	}
	return ids, next
}

func handlerPage(t *testing.T, s *server, q url.Values, limit int, cursor string) ([]string, *string) {
	t.Helper()
	qq := url.Values{}
	for k, v := range q {
		qq[k] = v
	}
	qq.Set("limit", fmt.Sprint(limit))
	if cursor != "" {
		qq.Set("cursor", cursor)
	}
	rec := httptest.NewRecorder()
	s.handleImagesList(rec, httptest.NewRequest("GET", "/api/images?"+qq.Encode(), nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/images?%s = %d %s", qq.Encode(), rec.Code, rec.Body)
	}
	var out struct {
		Items []struct {
			ID string `json:"id"`
		} `json:"items"`
		NextCursor *string `json:"nextCursor"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	ids := []string{}
	for _, it := range out.Items {
		ids = append(ids, it.ID)
	}
	return ids, out.NextCursor
}

// The rewritten list returns the same items, in the same order, with the same
// cursors as the pre-migV8 query, page after page.
func TestImagesListMatchesReferenceQuery(t *testing.T) {
	s := newTestServer(t)
	seedGalleryList(t, s)

	for _, q := range []url.Values{
		{},
		{"model": {"pony"}},
		{"session": {"s2"}},
		{"model": {"juggernaut-xl"}, "session": {"s1"}},
		{"style": {"ukiyoe"}},
		{"score": {"1"}},
		{"unrated": {"1"}},
		{"lora": {"none"}},
	} {
		for _, limit := range []int{7, 60} {
			name := fmt.Sprintf("%s/limit=%d", q.Encode(), limit)
			cursor, pages, total := "", 0, 0
			for {
				want, wantNext := referencePage(t, s, q, limit, cursor)
				got, gotNext := handlerPage(t, s, q, limit, cursor)
				if !slices.Equal(got, want) {
					t.Fatalf("%s page %d:\n got %v\nwant %v", name, pages, got, want)
				}
				if (gotNext == nil) != (wantNext == nil) || (gotNext != nil && *gotNext != *wantNext) {
					t.Fatalf("%s page %d: cursor %v, want %v", name, pages, gotNext, wantNext)
				}
				total += len(got)
				pages++
				if gotNext == nil {
					break
				}
				cursor = *gotNext
			}
			if q.Encode() == "" && total < 500 {
				t.Fatalf("%s: only %d rows, the seed is too small to mean anything", name, total)
			}
		}
	}

	// The blocked blob is gone under both ids that carry it.
	for _, id := range []string{fmt.Sprintf("i%03d-0", (77*37)%400), fmt.Sprintf("i%03d-0", (123*37)%400)} {
		var n int
		s.db.QueryRow(`SELECT COUNT(*) FROM gallery_recent WHERE id = ?`, id).Scan(&n)
		if n != 0 {
			t.Errorf("blocked image %s is in gallery_recent", id)
		}
	}
	// The gallery view (NOT IN instead of NOT EXISTS) holds the same rows.
	var diff int
	if err := s.db.QueryRow(`SELECT COUNT(*) FROM (
		SELECT * FROM gallery EXCEPT SELECT * FROM gallery_v7
		UNION ALL
		SELECT * FROM gallery_v7 EXCEPT SELECT * FROM gallery)`).Scan(&diff); err != nil {
		t.Fatal(err)
	}
	if diff != 0 {
		t.Errorf("gallery and the v7 view differ in %d rows", diff)
	}
}

func queryPlan(t *testing.T, s *server, q string, args ...any) string {
	t.Helper()
	rows, err := s.db.Query("EXPLAIN QUERY PLAN "+q, args...)
	if err != nil {
		t.Fatal(err)
	}
	defer rows.Close()
	var lines []string
	for rows.Next() {
		var id, parent, unused int
		var detail string
		if err := rows.Scan(&id, &parent, &unused, &detail); err != nil {
			t.Fatal(err)
		}
		lines = append(lines, detail)
	}
	return strings.Join(lines, "\n")
}

// The list walks nodes newest first through an index and stops at LIMIT: no
// sort over the whole table, no scan of images. Checked on an empty db (the
// planner's view of a production db without ANALYZE) and after ANALYZE.
func TestImagesListUsesCreatedAtIndex(t *testing.T) {
	s := newTestServer(t)
	cases := []struct {
		name, where, index string
		args               []any
	}{
		{"default", "1=1", "nodes_created", nil},
		{"cursor", "1=1 AND COALESCE(g.created_at,'') <= ? AND (COALESCE(g.created_at,''), g.id) < (?, ?)",
			"nodes_created", []any{"x", "x", "y"}},
		{"model", "1=1 AND g.model_id = ?", "nodes_model_created", []any{"pony"}},
		{"session", "1=1 AND g.session_id = ?", "nodes_session_created", []any{"s1"}},
	}
	check := func(stage string) {
		for _, c := range cases {
			plan := queryPlan(t, s, imagesListSQL(c.where), append(c.args, 61)...)
			bad := strings.Contains(plan, "USE TEMP B-TREE FOR ORDER BY") ||
				strings.Contains(plan, "SCAN i\n") || strings.HasSuffix(plan, "SCAN i") ||
				strings.Contains(plan, "SCAN bi") || strings.Contains(plan, "SCAN n\n")
			if bad || !strings.Contains(plan, "USING INDEX "+c.index) {
				t.Errorf("%s/%s: plan does not walk %s:\n%s", stage, c.name, c.index, plan)
			}
		}
		// The picker's DISTINCT model_id reads the index, not the nodes table.
		if plan := queryPlan(t, s, `SELECT DISTINCT model_id FROM nodes
			WHERE model_id IS NOT NULL AND model_id != '' ORDER BY model_id`); !strings.Contains(plan, "COVERING INDEX") {
			t.Errorf("%s: distinct model_id does not use a covering index:\n%s", stage, plan)
		}
	}
	check("empty")
	seedGalleryList(t, s)
	if _, err := s.db.Exec(`ANALYZE`); err != nil {
		t.Fatal(err)
	}
	check("analyzed")
}

// /api/meta's database half is computed once and then served from memory.
func TestMetaDBIsCached(t *testing.T) {
	s := newTestServer(t)
	a := s.metaDB()
	if _, err := s.db.Exec(`INSERT INTO sessions (id, title, model_id) VALUES ('s', 't', 'm');
		INSERT INTO nodes (id, session_id, prompt, style_id) VALUES ('n', 's', 'p', 'noir')`); err != nil {
		t.Fatal(err)
	}
	if b := s.metaDB(); b != a {
		t.Fatal("second call recomputed instead of serving the cache")
	}
	s.meta.mu.Lock()
	s.meta.at = s.meta.at.Add(-2 * metaTTL) // make it stale
	s.meta.mu.Unlock()
	if s.metaDB() != a {
		t.Fatal("a stale value must still be served while the refresh runs")
	}
	for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(5 * time.Millisecond) {
		s.meta.mu.Lock()
		busy := s.meta.busy
		s.meta.mu.Unlock()
		if !busy {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("background refresh did not finish")
		}
	}
	if got := s.metaDB().styles; !slices.Equal(got, []string{"noir"}) {
		t.Fatalf("styles after refresh = %v, want [noir]", got)
	}
}
