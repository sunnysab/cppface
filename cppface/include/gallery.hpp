// gallery.hpp
// Simple binary gallery for face embeddings.
#pragma once

#include "engine.hpp"
#include <array>
#include <opencv2/core.hpp>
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

    std::pair<std::string, float> query(const std::array<float, 512>& feat,
                                        float threshold) const;

    size_t size() const { return entries_.size(); }

private:
    bool load_bin(const std::string& path);
    bool save_bin(const std::string& path) const;
    bool build_from_dir(const std::string& faces_dir, Engine& engine);
    void rebuild_feature_mat();

    std::vector<GalleryEntry> entries_;
    cv::Mat feature_mat_; // rows = entries, cols = 512 (float32)
};
