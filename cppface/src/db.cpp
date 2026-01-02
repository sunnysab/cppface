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
    std::string sql = "INSERT INTO events(name,camera,image_path,timestamp) VALUES('"
        + escape_single_quotes(name) + "','"
        + escape_single_quotes(camera) + "','"
        + escape_single_quotes(image_path) + "','"
        + escape_single_quotes(timestamp_iso) + "');";
    exec(sql);
}
