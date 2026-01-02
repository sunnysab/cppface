#pragma once

#include <mutex>
#include <string>

class EventDB {
public:
    bool open(const std::string& path);
    void log_event(const std::string& name,
                   const std::string& camera,
                   const std::string& image_path,
                   const std::string& timestamp_iso);
private:
    void ensure_table();
    void exec(const std::string& sql);

    void* db_{nullptr}; // sqlite3*
    std::mutex mtx_;
};
