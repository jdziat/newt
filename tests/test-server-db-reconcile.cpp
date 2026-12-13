// Startup reconciliation of generation rows, against a REAL PostgreSQL server.
//
// ── WHY THIS EXISTS ─────────────────────────────────────────────────────────
//
// P1-14 fails, at startup, every generation row left in flight by a process that
// is gone. The first implementation swept `WHERE status IN ('pending','running')`
// with no host predicate — and the fleet points FOUR servers at the single
// shared SQLite database. A rolling deploy restarts them in sequence, so each
// restart would have marked every render live on the other three as `failed`,
// with a fabricated cause, in the one store that is meant to be authoritative
// (review F11).
//
// THE BITE: two servers, two owners, one schema. Server A's restart must
// reconcile exactly A's rows and leave B's in-flight rows untouched. Remove the
// `owner = $2` predicate and `two_servers_do_not_clobber_each_other` fails on
// its very first assertion.
//
// This drives the REAL `db_generations_reconcile_stale` against a real server —
// not a transcription of its SQL, which could drift from the function.
//
// ── RUNNING IT ──────────────────────────────────────────────────────────────
//
//   LLAMA_TEST_DB='postgresql://user:pw@host:5432/db?options=-csearch_path%3Dmyschema' \
//       ./build/bin/test-server-db-reconcile
//
// SKIPS (exit 0) when LLAMA_TEST_DB is unset, so it is harmless in a normal
// build. ALWAYS point it at a disposable schema: it creates, mutates and drops
// the `generations` table in whatever search_path it is given. Set
// LLAMA_TEST_DB_REQUIRED=1 to turn the skip into a failure for release
// gating.

#include "server-db.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

static int failures = 0;

#define TEST_ASSERT(cond, msg)                                                     \
    do {                                                                           \
        if (!(cond)) {                                                             \
            printf("  FAIL: %s\n        (%s:%d)\n", (msg), __FILE__, __LINE__);    \
            failures++;                                                            \
        }                                                                          \
    } while (0)

#define TEST_PASS(name) printf("PASSED: %s\n", (name))

#ifndef LLAMA_USE_POSTGRES

int main() {
    printf("test-server-db-reconcile: built without PostgreSQL support; nothing to test.\n");
    return 0;
}

#else

#include <libpq-fe.h>

static const char * g_dsn = nullptr;

// Direct SQL, used only to SET UP and INSPECT. The behaviour under test is
// reached exclusively through db_generations_reconcile_stale.
static bool raw_exec(const char * sql) {
    PGconn * c = PQconnectdb(g_dsn);
    if (PQstatus(c) != CONNECTION_OK) {
        printf("  cannot connect: %s\n", PQerrorMessage(c));
        PQfinish(c);
        return false;
    }
    PGresult * r = PQexec(c, sql);
    const ExecStatusType st = PQresultStatus(r);
    const bool ok = (st == PGRES_COMMAND_OK || st == PGRES_TUPLES_OK);
    if (!ok) {
        printf("  SQL failed: %s\n    %s\n", PQerrorMessage(c), sql);
    }
    PQclear(r);
    PQfinish(c);
    return ok;
}

static std::string raw_scalar(const std::string & sql) {
    PGconn * c = PQconnectdb(g_dsn);
    if (PQstatus(c) != CONNECTION_OK) { PQfinish(c); return "<no connection>"; }
    PGresult * r = PQexec(c, sql.c_str());
    std::string out = "<none>";
    if (PQresultStatus(r) == PGRES_TUPLES_OK && PQntuples(r) > 0) {
        out = PQgetisnull(r, 0, 0) ? "<null>" : PQgetvalue(r, 0, 0);
    }
    PQclear(r);
    PQfinish(c);
    return out;
}

static std::string status_of(const char * id) {
    return raw_scalar(std::string("SELECT status FROM generations WHERE id = '") + id + "'");
}

static std::string error_of(const char * id) {
    return raw_scalar(std::string("SELECT error FROM generations WHERE id = '") + id + "'");
}

// A row as some server would have written it, with an explicit owner and age.
// `owner == nullptr` writes SQL NULL: a row from before the column existed.
static void seed(const char * id, const char * owner, const char * status, int64_t created_at) {
    std::string sql = "INSERT INTO generations (id, type, model, status, created_at, prompt, owner) "
                      "VALUES ('" + std::string(id) + "', 'video', 'm.gguf', '" + status + "', " +
                      std::to_string(created_at) + ", 'p', " +
                      (owner ? ("'" + std::string(owner) + "'") : std::string("NULL")) + ")";
    raw_exec(sql.c_str());
}

static void reset_table() {
    raw_exec("DROP TABLE IF EXISTS generations");
}

// ── The identity function ───────────────────────────────────────────────────

static int test_owner_id_is_stable_and_distinct() {
    const int before = failures;

    // ── F16: THE IDENTITY MUST COME FROM THE MACHINE, NOT THE SOCKET ────────
    //
    // The first fix fed `params.hostname` into the owner id. That field is the
    // `--host` BIND ADDRESS, and deployment configs often set host to `"0.0.0.0"` on
    // every fleet host -- so all four servers computed the identical owner
    // "0.0.0.0:8080", `owner = $2` matched everybody's rows, and F11's
    // cross-host clobber reproduced exactly under the real deployed config.
    //
    // The previous version of this test seeded external host IPs
    // that `params.hostname` NEVER holds in production, so it modelled a reality
    // that does not exist and passed while the fleet was broken. These
    // assertions model the deployed config instead.

    const std::string bind_address = "0.0.0.0";   // what every fleet unit passes
    const int         fleet_port   = 8080;

    // (a) Two machines that BOTH BIND 0.0.0.0 must still be distinct. This is
    //     the exact production shape: the hostname component differs, the bind
    //     address does not.
    const std::string a = server_db_owner_id_from("gpu-node-a", fleet_port);
    const std::string b = server_db_owner_id_from("worker-001",   fleet_port);
    TEST_ASSERT(!a.empty() && !b.empty(), "a named machine must yield an owner id");
    TEST_ASSERT(a != b,
                "two fleet hosts both binding 0.0.0.0 computed the SAME owner -- this is F16, "
                "and every server's startup sweep then matches every other server's rows");

    // (b) The production entry point must not contain the bind address at all.
    //     It takes no hostname parameter, so there is no longer a channel through
    //     which one could arrive -- this pins that.
    const std::string live = server_db_owner_id(fleet_port);
    TEST_ASSERT(!live.empty(), "this machine must be identifiable");
    TEST_ASSERT(live.find(bind_address) == std::string::npos,
                "the computed owner contains the bind address 0.0.0.0; identity is being taken "
                "from the socket rather than from the machine (F16)");
    TEST_ASSERT(live != bind_address + ":" + std::to_string(fleet_port),
                "the computed owner IS the bind-address form that collided fleet-wide");

    // (c) And it really is this machine's name, not something incidental.
    TEST_ASSERT(live == server_db_owner_id_from(server_db_machine_id(), fleet_port),
                "the production owner must be machine-id + port");
    TEST_ASSERT(server_db_machine_id().find(bind_address) == std::string::npos,
                "the machine id must not be a bind address");

    // (d) STABLE ACROSS RESTARTS: a restarting server must recognise the rows it
    //     wrote before it died, which is the whole of P1-14. Nothing in the
    //     identity may vary per process -- a PID here would silently disable the
    //     feature while appearing to work.
    TEST_ASSERT(server_db_owner_id(fleet_port) == server_db_owner_id(fleet_port),
                "the same server must produce the same owner id every boot");
    TEST_ASSERT(server_db_owner_id_from("gpu-node-a", fleet_port) == a,
                "the owner id must be a pure function of machine and port");

    // (e) Two servers on ONE box must differ, which a bare machine name would
    //     collide -- hence the port.
    TEST_ASSERT(server_db_owner_id_from("gpu-node-a", 8080) !=
                server_db_owner_id_from("gpu-node-a", 8137),
                "two servers on one host must not share an owner id");

    // (f) An unidentifiable machine yields EMPTY, not a shared constant. A
    //     fallback like "unknown-host" would rebuild F16 by hand.
    TEST_ASSERT(server_db_owner_id_from("", fleet_port).empty(),
                "an unidentifiable machine must yield no owner, never a shared default");

    if (failures == before) { TEST_PASS("owner_id_is_stable_and_distinct"); }
    return failures;
}

// An unidentifiable server must sweep NOTHING -- see the guard in
// db_generations_reconcile_stale. Sweeping under `owner = ''` would group every
// such server together, which is F16 with extra steps.
static int test_unidentifiable_server_sweeps_nothing() {
    const int before = failures;
    const int64_t now = (int64_t) time(nullptr);

    reset_table();
    {
        server_db_ptr real = server_db_init(g_dsn, server_db_owner_id_from("gpu-node-a", 8080));
        if (real) { server_db_shutdown(real.get()); }   // creates the schema
    }
    seed("someone-elses-live-row", "worker-001:8080", "running", now - 10);
    seed("ancient-unowned",        nullptr,          "pending", now - UNOWNED_GENERATION_STALE_SECONDS - 60);

    server_db_ptr anon = server_db_init(g_dsn, "");
    TEST_ASSERT(anon != nullptr, "the anonymous server must still connect");
    if (anon) {
        int unowned = 0;
        const int swept = db_generations_reconcile_stale(anon.get(), "Interrupted by test", now,
                                                         &unowned);
        TEST_ASSERT(swept == 0 && unowned == 0,
                    "a server with no identity sweept rows anyway");
        TEST_ASSERT(status_of("someone-elses-live-row") == "running",
                    "an unidentifiable server clobbered another host's live render");
        TEST_ASSERT(status_of("ancient-unowned") == "pending",
                    "an unidentifiable server must not even clear ownerless rows; it cannot "
                    "prove it is not the one still rendering them");
        server_db_shutdown(anon.get());
    }

    if (failures == before) { TEST_PASS("unidentifiable_server_sweeps_nothing"); }
    return failures;
}

// ── THE F11 BITE ────────────────────────────────────────────────────────────

static int test_two_servers_do_not_clobber_each_other() {
    const int before = failures;
    const int64_t now = (int64_t) time(nullptr);

    // Two real fleet hosts, on the port they actually run, BOTH BINDING
    // 0.0.0.0 -- which is the configuration that made F16 invisible to the
    // previous version of this test. The owners differ only because the machine
    // name does; nothing here depends on a bind address.
    const std::string owner_a = server_db_owner_id_from("gpu-node-a", 8080);
    const std::string owner_b = server_db_owner_id_from("worker-001",   8080);
    TEST_ASSERT(owner_a != owner_b, "the two modelled fleet hosts must have distinct owners");

    reset_table();

    // Server A boots first: this creates the schema (migration) and gives us a
    // handle whose owner is A.
    server_db_ptr a = server_db_init(g_dsn, owner_a);
    TEST_ASSERT(a != nullptr, "server A must connect");
    if (!a) { return failures; }

    // Now the fleet's actual state at the moment of a rolling deploy:
    //   A left two rows in flight when it died a moment ago.
    //   B is rendering RIGHT NOW — two rows, seconds old, very much alive.
    seed("a-crashed-1", owner_a.c_str(), "pending", now - 30);
    seed("a-crashed-2", owner_a.c_str(), "running", now - 20);
    seed("b-live-1",    owner_b.c_str(), "pending", now - 10);
    seed("b-live-2",    owner_b.c_str(), "running", now - 5);
    // And one row each of A's and B's that already finished. Terminal states are
    // never touched by anyone.
    seed("a-done",      owner_a.c_str(), "completed", now - 900);
    seed("b-failed",    owner_b.c_str(), "failed",    now - 900);

    int unowned = 0;
    const int swept = db_generations_reconcile_stale(a.get(), "Interrupted by test", now, &unowned);

    // A reconciles exactly its own two.
    TEST_ASSERT(swept == 2, "server A must fail exactly the two rows it left in flight");
    TEST_ASSERT(status_of("a-crashed-1") == "failed", "A's crashed row must be failed");
    TEST_ASSERT(status_of("a-crashed-2") == "failed", "A's running row must be failed");

    // ── THE ASSERTION THE WHOLE FINDING IS ABOUT ──────────────────────────
    // B is mid-render on another host. Its rows must be exactly as they were.
    TEST_ASSERT(status_of("b-live-1") == "pending",
                "server A's restart marked another host's LIVE render as failed -- this is F11, "
                "and a rolling deploy does it once per host");
    TEST_ASSERT(status_of("b-live-2") == "running",
                "server A's restart clobbered another host's in-flight row");
    TEST_ASSERT(error_of("b-live-1") == "<null>",
                "a live row on another host was given a fabricated failure cause");

    // Terminal rows are inert.
    TEST_ASSERT(status_of("a-done")   == "completed", "a completed row must never be re-failed");
    TEST_ASSERT(status_of("b-failed") == "failed",    "a failed row must be left alone");

    TEST_ASSERT(unowned == 0, "no ownerless rows were seeded, so none may be swept");

    // And now B restarts, as the rolling deploy reaches it. B reconciles its own
    // two, and A's — already terminal — do not move again.
    {
        server_db_ptr b = server_db_init(g_dsn, owner_b);
        TEST_ASSERT(b != nullptr, "server B must connect");
        if (b) {
            const int swept_b = db_generations_reconcile_stale(b.get(), "Interrupted by test", now,
                                                               nullptr);
            TEST_ASSERT(swept_b == 2, "server B must fail exactly its own two rows");
            TEST_ASSERT(status_of("b-live-1") == "failed", "B's own row must be failed on B's boot");
            server_db_shutdown(b.get());
        }
    }

    // A restarting a SECOND time finds nothing left of its own to do. The sweep
    // is idempotent, which is what makes it safe on every boot.
    {
        const int again = db_generations_reconcile_stale(a.get(), "Interrupted by test", now, nullptr);
        TEST_ASSERT(again == 0, "a second sweep must find nothing; the first already terminalised it");
    }

    server_db_shutdown(a.get());
    if (failures == before) { TEST_PASS("two_servers_do_not_clobber_each_other"); }
    return failures;
}

// ── Pre-ownership rows: age-gated, never claimed ────────────────────────────

static int test_ownerless_rows_are_age_gated() {
    const int before = failures;
    const int64_t now = (int64_t) time(nullptr);
    const std::string owner_a = server_db_owner_id_from("gpu-node-a", 8080);

    reset_table();
    server_db_ptr a = server_db_init(g_dsn, owner_a);
    TEST_ASSERT(a != nullptr, "server A must connect");
    if (!a) { return failures; }

    // The 13-forever-pending class the review found in prod: written before the
    // owner column existed, and far too old for any render to still hold them.
    seed("old-unowned", nullptr, "pending", now - UNOWNED_GENERATION_STALE_SECONDS - 60);
    // And the case that makes claim-by-null unsafe: an un-upgraded fleet host,
    // mid-migration, writing owner-less rows for a render that is running NOW.
    seed("fresh-unowned", nullptr, "pending", now - 60);

    int unowned = 0;
    const int swept = db_generations_reconcile_stale(a.get(), "Interrupted by test", now, &unowned);

    TEST_ASSERT(swept == 0, "neither ownerless row belongs to A, so A's own count must be 0");
    TEST_ASSERT(unowned == 1, "exactly the aged ownerless row must be swept");
    TEST_ASSERT(status_of("old-unowned") == "failed",
                "a pre-ownership row older than the gate must be cleared; these are the rows "
                "that sat 'pending' forever and poisoned /history");
    TEST_ASSERT(status_of("fresh-unowned") == "pending",
                "a RECENT ownerless row was failed -- on a fleet mid-upgrade that is an "
                "un-upgraded host's live render, and this is F11 wearing a migration hat");

    // ── Rows the F16-broken build stamped ────────────────────────────────
    //
    // That build wrote the BIND ADDRESS as the owner, so every fleet server
    // stamped "0.0.0.0:8080" -- a value that identifies nobody and that no fixed
    // server will ever match with `owner = $2`. Left alone, such a row sits
    // 'pending' forever, which is exactly the condition P1-14 exists to clear.
    // It is unattributable, so it takes the unowned treatment: age gate, never
    // claimed.
    //
    // No such row exists in our fleet -- the defect never deployed -- but the
    // commit carrying it is public.
    {
        seed("legacy-bind-old",   "0.0.0.0:8080", "pending",
             now - UNOWNED_GENERATION_STALE_SECONDS - 60);
        seed("legacy-bind-fresh", "0.0.0.0:8080", "running", now - 60);

        int unowned3 = 0;
        db_generations_reconcile_stale(a.get(), "Interrupted by test", now, &unowned3);
        TEST_ASSERT(status_of("legacy-bind-old") == "failed",
                    "a row stamped with the bind address by the broken build would sit pending "
                    "forever; it must be reclaimed on age like any other unowned row");
        TEST_ASSERT(status_of("legacy-bind-fresh") == "running",
                    "a RECENT bind-address row may still be a live render on a host that has not "
                    "been upgraded yet, and must not be failed");
        TEST_ASSERT(unowned3 >= 1, "the bind-address row must be counted as unowned, not owned");
        TEST_ASSERT(error_of("legacy-bind-old").find("0.0.0.0:") != std::string::npos,
                    "the recorded cause must name the bind-address form so an operator can tell "
                    "what these rows are");
    }

    // The gate is a boundary, so check the far side of it too: advancing the
    // clock past the gate must sweep the row that was just protected.
    {
        const int64_t later = now + UNOWNED_GENERATION_STALE_SECONDS + 120;
        int unowned2 = 0;
        db_generations_reconcile_stale(a.get(), "Interrupted by test", later, &unowned2);
        // Asserted on the ROWS, not on a count: both the ownerless and the
        // bind-address-stamped "fresh" rows are past the gate by now, and an
        // exact count here would break every time a case is added without the
        // behaviour changing at all.
        TEST_ASSERT(unowned2 >= 1, "once past the gate the formerly-fresh rows must be swept");
        TEST_ASSERT(status_of("fresh-unowned") == "failed", "the age gate must eventually fire");
        TEST_ASSERT(status_of("legacy-bind-fresh") == "failed",
                    "a bind-address row must also be reclaimed once it is past the gate");
    }

    // The reason recorded on an ownerless row must say WHY it was safe to sweep,
    // because the confidence is different from an owned row's.
    const std::string why = error_of("old-unowned");
    TEST_ASSERT(why.find("predates per-server ownership") != std::string::npos,
                "an ownerless sweep must record that it was cleared on age, not on ownership");

    server_db_shutdown(a.get());
    if (failures == before) { TEST_PASS("ownerless_rows_are_age_gated"); }
    return failures;
}

// ── Rows written through the real insert path carry an owner ────────────────

static int test_created_rows_are_stamped_with_the_owner() {
    const int before = failures;
    const int64_t now = (int64_t) time(nullptr);
    const std::string owner_a = server_db_owner_id_from("gpu-node-a", 8080);

    reset_table();
    server_db_ptr a = server_db_init(g_dsn, owner_a);
    TEST_ASSERT(a != nullptr, "server A must connect");
    if (!a) { return failures; }

    // Through the REAL create path, not a hand-written INSERT: if the writer
    // ever stops stamping the owner, the sweep silently stops matching and P1-14
    // regresses to doing nothing at all. That failure is invisible from the
    // sweep's own tests, so it is pinned here.
    db_generation_create(a.get(), "made-by-a", "video", "m.gguf", now, "p", "", json::object());

    // The writer is asynchronous; shutdown drains it.
    server_db_shutdown(a.get());

    TEST_ASSERT(raw_scalar("SELECT owner FROM generations WHERE id = 'made-by-a'") == owner_a,
                "a row written by this server must carry this server's owner id, or the sweep "
                "can never match it again");

    // And it is therefore reconcilable by the same server on its next boot.
    {
        server_db_ptr a2 = server_db_init(g_dsn, owner_a);
        if (a2) {
            const int swept = db_generations_reconcile_stale(a2.get(), "Interrupted by test", now,
                                                             nullptr);
            TEST_ASSERT(swept == 1, "the server that wrote the row must reconcile it on restart");
            server_db_shutdown(a2.get());
        }
    }

    if (failures == before) { TEST_PASS("created_rows_are_stamped_with_the_owner"); }
    return failures;
}

int main() {
    g_dsn = getenv("LLAMA_TEST_DB");
    if (g_dsn == nullptr || g_dsn[0] == '\0') {
        const char * required = getenv("LLAMA_TEST_DB_REQUIRED");
        if (required && required[0] == '1') {
            printf("FAIL: LLAMA_TEST_DB is unset and LLAMA_TEST_DB_REQUIRED=1.\n");
            return 1;
        }
        // EXIT 77, NOT 0 (review F17). `ctest` reported this as **Passed** when
        // the database was absent, so CI could go green having never run the
        // bite at all -- a test that cannot fail is worse than no test, because
        // it is counted. 77 is the code declared as SKIP_RETURN_CODE in
        // tests/CMakeLists.txt, so ctest reports "Skipped" instead.
        fprintf(stderr,
                "\n*** test-server-db-reconcile SKIPPED: LLAMA_TEST_DB is not set. ***\n"
                "*** The F11/F16 two-server reconciliation bite DID NOT RUN.            ***\n"
                "*** Set LLAMA_TEST_DB to a disposable PostgreSQL schema, or       ***\n"
                "*** LLAMA_TEST_DB_REQUIRED=1 to make this a failure.              ***\n\n");
        printf("test-server-db-reconcile: SKIPPED (no LLAMA_TEST_DB).\n");
        return 77;
    }

    printf("=== Generation reconciliation, against a real PostgreSQL ===\n\n");

    test_owner_id_is_stable_and_distinct();
    test_two_servers_do_not_clobber_each_other();
    test_unidentifiable_server_sweeps_nothing();
    test_ownerless_rows_are_age_gated();
    test_created_rows_are_stamped_with_the_owner();

    reset_table();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d assertion(s) FAILED\n", failures);
    return 1;
}

#endif // LLAMA_USE_POSTGRES
