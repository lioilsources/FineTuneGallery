package main

import (
	"testing"
	"time"
)

// Two writers at once: the second must wait for the first, not fail with
// SQLITE_BUSY. The second one reads before it writes, which is the case a
// deferred transaction cannot survive.
func TestConcurrentWritersWait(t *testing.T) {
	db := newTestServer(t).db
	const ins = `INSERT INTO sessions (id, title, model_id, app_updated_at) VALUES (?, 't', 'm', '2026-01-01')`

	tx1, err := db.Begin()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tx1.Exec(ins, "a"); err != nil {
		t.Fatal(err)
	}

	done := make(chan error, 1)
	go func() {
		tx2, err := db.Begin()
		if err != nil {
			done <- err
			return
		}
		defer tx2.Rollback()
		var n int
		if err := tx2.QueryRow(`SELECT count(*) FROM sessions`).Scan(&n); err != nil {
			done <- err
			return
		}
		if _, err := tx2.Exec(ins, "b"); err != nil {
			done <- err
			return
		}
		done <- tx2.Commit()
	}()

	time.Sleep(300 * time.Millisecond)
	if err := tx1.Commit(); err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil {
		t.Fatalf("second writer: %v", err)
	}
}
