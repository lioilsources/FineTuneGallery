// finetune-gallery server: ingest endpoint for the Ol1nLLM app's session
// exports, a flat rating gallery (embedded Svelte SPA), WD14 auto-captioning,
// and a kohya-ss dataset builder. Runs on the NAS (no GPU); training runs on
// the GPU box via train/run.sh consuming the built packages.
package main

import (
	"database/sql"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

type server struct {
	db         *sql.DB
	dataDir    string
	captioner  *Captioner
	translator *Translator
	judge      *Judge
	catalog    *Catalog
	meta       metaCache
}

func env(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func main() {
	// Subcommands share the binary so they share the DB layer and the
	// translator — a benchmark that used a copy of either would measure the
	// copy. `finetune-gallery tagbench -h`.
	if len(os.Args) > 1 && os.Args[1] == "tagbench" {
		os.Exit(runTagbench(os.Args[2:]))
	}
	if len(os.Args) > 1 && os.Args[1] == "judgebench" {
		os.Exit(runJudgebench(os.Args[2:]))
	}
	if len(os.Args) > 1 && os.Args[1] == "taxobench" {
		os.Exit(runTaxobench(os.Args[2:]))
	}

	addr := env("FINETUNE_ADDR", ":8092")
	dataDir := env("FINETUNE_DATA", "/data")
	taggerURL := env("TAGGER_URL", "http://wd14:8000")
	// The LLM gateway on the LAN (AiStack gateway → LiteLLM). Empty disables
	// prompt translation; the app then sends prose and records translated=false.
	gatewayURL := env("LLM_GATEWAY_URL", "")
	translateModel := env("TRANSLATE_MODEL", "prompt-tags")
	// The VL judge's LiteLLM alias (AiStack: qwen36, temperature 0). The alias
	// is part of the judge's version, so changing it starts a new calibration.
	judgeModel := env("JUDGE_MODEL", "judge")
	// The GPU box's ComfyUI, for the model picker. Empty means the picker is
	// built from the registry and the gallery alone — the same list this
	// server served before, minus any checkpoint added since.
	comfyURL := env("COMFYUI_URL", "")
	// Content taxonomy (taxo/): facets, temperature slider and filters, the
	// import endpoint. The minor block is not behind this flag.
	taxoEnabled = env("FINETUNE_TAXONOMY", "") == "1"
	// Public instance: every list and blob is the shared view (safe, not
	// unsure). Meaningless without the taxonomy, so it refuses to start.
	taxoPublicView = env("FINETUNE_PUBLIC_VIEW", "") == "1"
	if taxoPublicView && !taxoEnabled {
		log.Fatal("FINETUNE_PUBLIC_VIEW=1 needs FINETUNE_TAXONOMY=1 (no temperature, no safe view)")
	}
	// The GPU batch's own token (calibration.go): opens the taxonomy import
	// and the thresholds, nothing else. Empty = no worker access.
	workerToken = env("WORKER_TOKEN", "")
	workerAccessClients = parseClientIDs(env("WORKER_ACCESS_CLIENT_IDS", ""))

	for _, sub := range []string{"images", "thumbs", "datasets", "stylemaps", "db", "tmp"} {
		if err := os.MkdirAll(filepath.Join(dataDir, sub), 0o755); err != nil {
			log.Fatalf("mkdir %s: %v", sub, err)
		}
	}

	db, err := openDB(filepath.Join(dataDir, "db", "finetune.sqlite"))
	if err != nil {
		log.Fatalf("open db: %v", err)
	}
	defer db.Close()

	s := &server{db: db, dataDir: dataDir}
	s.captioner = NewCaptioner(db, taggerURL, dataDir, s.blobPath)
	go s.captioner.Run()
	s.translator = NewTranslator(db, gatewayURL, translateModel, taggerURL)
	if s.translator.Enabled() {
		go s.translator.Run()
	}
	s.judge = NewJudge(db, gatewayURL, judgeModel, s.blobPath, webPoses())
	if s.judge.Enabled() {
		judgeFilterVersion = s.judge.Version()
		go s.judge.Run()
	}
	s.catalog = NewCatalog(db, comfyURL)
	// One synchronous pass so the first /api/meta already carries the merge;
	// Run keeps it current from there. An unreachable box is not fatal — the
	// snapshot is built either way.
	if err := s.catalog.Refresh(); err != nil {
		log.Printf("catalog: initial refresh: %v", err)
	}
	go s.catalog.Run()
	// Warm the /api/meta cache so the first visitor does not pay for it.
	go s.metaDB()
	go func() {
		if n := sweepMinors(db); n > 0 {
			log.Printf("taxonomy: startup sweep changed %d block states", n)
		}
	}()

	mux := http.NewServeMux()

	// Ingest (Ol1nLLM app → here).
	mux.HandleFunc("POST /api/ingest/manifest", s.handleIngestManifest)
	mux.HandleFunc("PUT /api/ingest/images/{sha256}", s.handleIngestBlob)
	mux.HandleFunc("POST /api/ingest/sessions/{id}/finalize", s.handleIngestFinalize)

	// Gallery.
	mux.HandleFunc("GET /api/images", s.handleImagesList)
	mux.HandleFunc("GET /api/images/{id}", s.handleImageDetail)
	mux.HandleFunc("PUT /api/images/{id}/rating", s.handleRatingPut)
	mux.HandleFunc("PUT /api/images/{id}/aspects", s.handleAspectsPut)
	mux.HandleFunc("PUT /api/images/{id}/criteria", s.handleCriteriaPut)
	mux.HandleFunc("PUT /api/images/{id}/caption", s.handleCaptionPut)
	mux.HandleFunc("POST /api/images/{id}/autocaption", s.handleAutocaption)
	mux.HandleFunc("/api/aspects", s.handleAspects) // GET list + POST create
	mux.HandleFunc("GET /api/sessions", s.handleSessions)
	mux.HandleFunc("DELETE /api/sessions/{id}", s.handleSessionDelete)
	mux.HandleFunc("GET /api/stats", s.handleStats)
	mux.HandleFunc("GET /api/eval", s.handleEval)
	mux.HandleFunc("POST /api/translate", s.handleTranslate)
	mux.HandleFunc("POST /api/images/{id}/judge", s.handleJudgeImage)
	mux.HandleFunc("POST /api/judge/sweep", s.handleJudgeSweep)
	mux.HandleFunc("GET /api/judge", s.handleJudgeStatus)
	mux.HandleFunc("GET /api/meta", s.handleMeta)

	// Content taxonomy (FINETUNE_TAXONOMY=1).
	mux.HandleFunc("POST /api/taxonomy/import", s.handleTaxonomyImport)
	mux.HandleFunc("GET /api/taxonomy/thresholds", s.handleThresholdsGet)
	mux.HandleFunc("PUT /api/taxonomy/thresholds", s.handleThresholdsPut)
	mux.HandleFunc("GET /api/taxonomy/audit", s.handleTaxonomyAudit)
	mux.HandleFunc("GET /api/taxonomy/kappa", s.handleTaxoKappa)
	mux.HandleFunc("GET /api/images/{id}/taxonomy", s.handleImageTaxonomy)
	mux.HandleFunc("PUT /api/images/{id}/taxonomy", s.handleImageTaxonomyPut)
	mux.HandleFunc("GET /api/images/{id}/similar", s.handleSimilar)

	// Datasets.
	mux.HandleFunc("GET /api/datasets", s.handleDatasetsList)
	mux.HandleFunc("POST /api/datasets", s.handleDatasetCreate)
	mux.HandleFunc("GET /api/datasets/{id}", s.handleDatasetDetail)
	mux.HandleFunc("PUT /api/datasets/{id}", s.handleDatasetUpdate)
	mux.HandleFunc("DELETE /api/datasets/{id}", s.handleDatasetDelete)
	mux.HandleFunc("POST /api/datasets/{id}/items", s.handleDatasetItems)
	mux.HandleFunc("POST /api/datasets/{id}/items/from-filter", s.handleDatasetFromFilter)
	mux.HandleFunc("POST /api/datasets/{id}/build", s.handleDatasetBuild)
	mux.HandleFunc("GET /api/datasets/{id}/download", s.handleDatasetDownload)

	// Images + SPA.
	mux.HandleFunc("GET /img/{sha256}", s.handleImg)
	mux.HandleFunc("GET /thumb/{sha256}", s.handleThumb)
	// Style-map packs for the app's picker (static, built by Ol1nLLM tools/stylemap).
	mux.HandleFunc("GET /stylemaps/{path...}", s.handleStylemap)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
	})
	mux.Handle("/", s.webHandler())

	srv := &http.Server{
		Addr:              addr,
		Handler:           logRequests(workerAuth(mux)),
		ReadHeaderTimeout: 10 * time.Second,
	}
	log.Printf("finetune-gallery listening on %s (data: %s, tagger: %s, llm gateway: %q, comfyui: %q)",
		addr, dataDir, taggerURL, gatewayURL, comfyURL)
	log.Fatal(srv.ListenAndServe())
}

func logRequests(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		next.ServeHTTP(w, r)
		// Keep image/thumb serving out of the log noise.
		if r.URL.Path != "/healthz" && !hasPrefixAny(r.URL.Path, "/img/", "/thumb/", "/assets/", "/stylemaps/") {
			log.Printf("%s %s (%s)", r.Method, r.URL.Path, time.Since(start).Round(time.Millisecond))
		}
	})
}

func hasPrefixAny(s string, prefixes ...string) bool {
	for _, p := range prefixes {
		if len(s) >= len(p) && s[:len(p)] == p {
			return true
		}
	}
	return false
}
