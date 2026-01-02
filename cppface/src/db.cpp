#include "db.hpp"

#include <sqlite3.h>
#include <spdlog/spdlog.h>

namespace {
std::string escape_single_quotes(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        out.push_back(c);
        if (c == '\'') out.push_back('\'');
    }
    return out;
}
} // namespace

bool EventDB::open(const std::string& path) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (db_) return true;
    if (sqlite3_open(path.c_str(), reinterpret_cast<sqlite3**>(&db_)) != SQLITE_OK) {
        spdlog::error("Failed to open sqlite db {}: {}", path, sqlite3_errmsg(reinterpret_cast<sqlite3*>(db_)));
        db_ = nullptr;
        return false;
    }
    ensure_table();
    return true;
}

EventDB::~EventDB() {
    std::lock_guard<std::mutex> lock(mtx_);
    if (stmt_insert_) sqlite3_finalize(reinterpret_cast<sqlite3_stmt*>(stmt_insert_));
    if (db_) sqlite3_close(reinterpret_cast<sqlite3*>(db_));
}

void EventDB::ensure_table() {
    const char* sql =
        "CREATE TABLE IF NOT EXISTS events ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT,"
        "name TEXT,"
        "camera TEXT,"
        "image_path TEXT,"
        "timestamp TEXT"
        ");";
    exec(sql);
}

void EventDB::exec(const std::string& sql) {
    char* errmsg = nullptr;
    if (sqlite3_exec(reinterpret_cast<sqlite3*>(db_), sql.c_str(), nullptr, nullptr, &errmsg) != SQLITE_OK) {
        spdlog::error("SQLite exec failed: {}", errmsg ? errmsg : "unknown");
    }
    if (errmsg) sqlite3_free(errmsg);
}

void EventDB::log_event(const std::string& name,
                        const std::string& camera,
                        const std::string& image_path,
                        const std::string& timestamp_iso) {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!db_) return;
    if (!stmt_insert_) {
        const char* sql = "INSERT INTO events(name,camera,image_path,timestamp) VALUES(?,?,?,?)";
        if (sqlite3_prepare_v2(reinterpret_cast<sqlite3*>(db_), sql, -1,
                               reinterpret_cast<sqlite3_stmt**>(&stmt_insert_), nullptr) != SQLITE_OK) {
            spdlog::error("Prepare insert failed: {}", sqlite3_errmsg(reinterpret_cast<sqlite3*>(db_)));
            return;
        }
    }

    auto* stmt = reinterpret_cast<sqlite3_stmt*>(stmt_insert_);
    sqlite3_bind_text(stmt, 1, name.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, camera.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, image_path.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 4, timestamp_iso.c_str(), -1, SQLITE_TRANSIENT);

    if (sqlite3_step(stmt) != SQLITE_DONE) {
        spdlog::error("Insert failed: {}", sqlite3_errmsg(reinterpret_cast<sqlite3*>(db_)));
    }
    sqlite3_reset(stmt);
}
