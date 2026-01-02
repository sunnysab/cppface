#pragma once

#include <mutex>
#include <string>

class EventDB {
public:
    bool open(const std::string& path);
    ~EventDB();
    void log_event(const std::string& name,
                   const std::string& camera,
                   const std::string& image_path,
                   const std::string& timestamp_iso);
private:
    void ensure_table();
    void exec(const std::string& sql);

    void* db_{nullptr}; // sqlite3*
    void* stmt_insert_{nullptr}; // sqlite3_stmt*
    std::mutex mtx_;
};
