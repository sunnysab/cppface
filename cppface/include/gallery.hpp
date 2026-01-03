// gallery.hpp
// Simple binary gallery for face embeddings.
#pragma once

#include "engine.hpp"
#include <array>
#include <faiss/IndexFlat.h>
#include <memory>
#include <opencv2/core.hpp>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

struct GalleryEntry {
    std::string name;
    std::array<float, 512> feature;
};

class Gallery {
public:
    bool load_or_build(const std::string& faces_dir,
                       const std::string& feature_bin_path,
                       Engine& engine);
    bool rebuild(const std::string& faces_dir,
                 const std::string& feature_bin_path,
                 Engine& engine,
                 size_t max_threads = 0);

    std::pair<std::string, float> query(const std::array<float, 512>& feat,
                                        float threshold) const;

    size_t size() const { return entries_.size(); }
    bool add_entry(const std::string& name,
                   const std::array<float, 512>& feat,
                   bool persist = false,
                   const std::string& bin_path = "");

private:
    bool load_bin(const std::string& path);
    bool save_bin(const std::string& path) const;
    bool build_from_dir(const std::string& faces_dir, Engine& engine, size_t max_threads);
    void rebuild_feature_mat();
    void rebuild_faiss_index();

    std::vector<GalleryEntry> entries_;
    cv::Mat feature_mat_; // rows = entries, cols = 512 (float32)
    std::unique_ptr<faiss::IndexFlatIP> index_;
    std::string feature_bin_path_;
    mutable std::mutex mtx_;
    size_t pending_save_ = 0;
};
