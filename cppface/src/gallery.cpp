#include "gallery.hpp"
#include "utils.hpp"

#include <atomic>
#include <algorithm>
#include <cctype>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <spdlog/spdlog.h>
#include <jpeglib.h>

namespace fs = std::filesystem;

namespace {
constexpr char kMagic[4] = {'F', 'T', 'D', 'B'};
constexpr uint32_t kVersion = 1;

struct JpegErr {
    jpeg_error_mgr pub;
    jmp_buf setjmp_buf;
    bool warned = false;
    char msg[JMSG_LENGTH_MAX] = {0};
};

void jpeg_error_exit(j_common_ptr cinfo) {
    auto* err = reinterpret_cast<JpegErr*>(cinfo->err);
    (*cinfo->err->format_message)(cinfo, err->msg);
    longjmp(err->setjmp_buf, 1);
}

void jpeg_emit_message(j_common_ptr cinfo, int msg_level) {
    auto* err = reinterpret_cast<JpegErr*>(cinfo->err);
    if (msg_level <= 0) {
        err->warned = true;
        (*cinfo->err->format_message)(cinfo, err->msg);
    }
}

bool jpeg_probe_warning(const fs::path& path, std::string& out) {
    FILE* fp = std::fopen(path.string().c_str(), "rb");
    if (!fp) return false;
    jpeg_decompress_struct cinfo{};
    JpegErr jerr{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_error_exit;
    jerr.pub.emit_message = jpeg_emit_message;
    bool created = false;
    if (setjmp(jerr.setjmp_buf)) {
        if (created) jpeg_destroy_decompress(&cinfo);
        std::fclose(fp);
        out = jerr.msg;
        return true;
    }
    jpeg_create_decompress(&cinfo);
    created = true;
    jpeg_stdio_src(&cinfo, fp);
    jpeg_read_header(&cinfo, TRUE);
    jpeg_destroy_decompress(&cinfo);
    std::fclose(fp);
    if (jerr.warned) {
        out = jerr.msg;
        return true;
    }
    return false;
}

bool is_jpeg_ext(const std::string& ext) {
    if (ext.size() != 4 && ext.size() != 5) return false;
    std::string lower;
    lower.reserve(ext.size());
    for (char c : ext) lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    return lower == ".jpg" || lower == ".jpeg";
}
}

bool Gallery::rebuild(const std::string& faces_dir,
                      const std::string& feature_bin_path,
                      Engine& engine,
                      size_t max_threads) {
    if (!build_from_dir(faces_dir, engine, max_threads)) return false;
    save_bin(feature_bin_path);
    pending_save_ = 0;
    return true;
}

bool Gallery::load_or_build(const std::string& faces_dir,
                            const std::string& feature_bin_path,
                            Engine& engine) {
    feature_bin_path_ = feature_bin_path;
    if (fs::exists(feature_bin_path) && load_bin(feature_bin_path)) {
        spdlog::info("Loaded gallery from {}", feature_bin_path);
        rebuild_feature_mat();
        rebuild_faiss_index();
        pending_save_ = 0;
        return true;
    }
    spdlog::warn("Failed to load {}, rebuilding from {}", feature_bin_path, faces_dir);
    if (!build_from_dir(faces_dir, engine, 0)) return false;
    save_bin(feature_bin_path);
    return true;
}

std::pair<std::string, float> Gallery::query(const std::array<float, 512>& feat,
                                             float threshold) const {
    std::lock_guard<std::mutex> lock(mtx_);
    if (index_ && index_->ntotal > 0) {
        faiss::idx_t label = -1;
        float score = -1.0f;
        index_->search(1, feat.data(), 1, &score, &label);
        if (label >= 0 && static_cast<size_t>(label) < entries_.size() &&
            score >= threshold) {
            return {entries_[static_cast<size_t>(label)].name, score};
        }
        return {"", score};
    }
    if (!feature_mat_.empty()) {
        cv::Mat query_vec(512, 1, CV_32F, const_cast<float*>(feat.data()));
        cv::Mat scores = feature_mat_ * query_vec; // [N,1]
        double max_val = -1.0;
        int max_idx[2] = {-1, -1};
        cv::minMaxIdx(scores, nullptr, &max_val, nullptr, max_idx);
        if (max_idx[0] >= 0 && static_cast<size_t>(max_idx[0]) < entries_.size() &&
            static_cast<float>(max_val) >= threshold) {
            return {entries_[static_cast<size_t>(max_idx[0])].name, static_cast<float>(max_val)};
        }
        return {"", static_cast<float>(max_val)};
    } else {
        float best = -1.0f;
        std::string best_name;
        for (const auto& e : entries_) {
            float sim = cosine_similarity(feat, e.feature);
            if (sim > best) {
                best = sim;
                best_name = e.name;
            }
        }
        if (best >= threshold) return {best_name, best};
        return {"", best};
    }
}

bool Gallery::load_bin(const std::string& path) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) return false;
    char magic[4];
    fin.read(magic, 4);
    if (std::memcmp(magic, kMagic, 4) != 0) return false;
    uint32_t version = 0;
    uint32_t count = 0;
    fin.read(reinterpret_cast<char*>(&version), sizeof(version));
    fin.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (version != kVersion) return false;
    entries_.clear();
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t name_len = 0;
        fin.read(reinterpret_cast<char*>(&name_len), sizeof(name_len));
        if (name_len == 0 || name_len > 1024) return false;
        std::string name(name_len, '\0');
        fin.read(name.data(), name_len);
        GalleryEntry entry;
        entry.name = name;
        fin.read(reinterpret_cast<char*>(entry.feature.data()), sizeof(float) * 512);
        if (!fin) return false;
        entries_.push_back(std::move(entry));
    }
    return true;
}

bool Gallery::save_bin(const std::string& path) const {
    std::ofstream fout(path, std::ios::binary | std::ios::trunc);
    if (!fout) return false;
    fout.write(kMagic, 4);
    uint32_t version = kVersion;
    uint32_t count = static_cast<uint32_t>(entries_.size());
    fout.write(reinterpret_cast<const char*>(&version), sizeof(version));
    fout.write(reinterpret_cast<const char*>(&count), sizeof(count));
    for (const auto& e : entries_) {
        uint32_t len = static_cast<uint32_t>(e.name.size());
        fout.write(reinterpret_cast<const char*>(&len), sizeof(len));
        fout.write(e.name.data(), len);
        fout.write(reinterpret_cast<const char*>(e.feature.data()), sizeof(float) * 512);
    }
    spdlog::info("Saved gallery: {} entries -> {}", entries_.size(), path);
    return true;
}

bool Gallery::build_from_dir(const std::string& faces_dir, Engine& engine, size_t max_threads) {
    {
        std::lock_guard<std::mutex> lock(mtx_);
        entries_.clear();
        feature_mat_.release();
        index_.reset();
    }
    if (!fs::exists(faces_dir)) {
        spdlog::error("Faces directory not found: {}", faces_dir);
        return false;
    }
    std::vector<fs::path> paths;
    for (auto& p : fs::recursive_directory_iterator(faces_dir)) {
        if (!p.is_regular_file()) continue;
        const auto ext = p.path().extension().string();
        if (ext != ".jpg" && ext != ".png" && ext != ".jpeg" && ext != ".bmp" &&
            ext != ".JPG" && ext != ".PNG" && ext != ".JPEG" && ext != ".BMP") continue;
        paths.push_back(p.path());
    }
    if (paths.empty()) return false;

    auto ctx = engine.context();
    unsigned workers = 0;
    if (max_threads > 0) {
        workers = static_cast<unsigned>(max_threads);
    } else {
        workers = std::thread::hardware_concurrency();
    }
    if (workers == 0) workers = 4;
    workers = static_cast<unsigned>(std::min<size_t>(workers, paths.size()));
    spdlog::info("Found {} images, starting parallel enrollment with {} workers...", paths.size(), workers);
    std::vector<std::vector<GalleryEntry>> locals(workers);
    std::atomic<size_t> next_idx{0};
    std::vector<std::thread> threads;
    threads.reserve(workers);

    for (unsigned w = 0; w < workers; ++w) {
        threads.emplace_back([&, w] {
            Engine eng(ctx);
            auto& local = locals[w];
            while (true) {
                size_t idx = next_idx.fetch_add(1);
                if (idx >= paths.size()) break;
                const auto& path = paths[idx];
                std::string jpeg_warn;
                if (is_jpeg_ext(path.extension().string()) &&
                    jpeg_probe_warning(path, jpeg_warn)) {
                    spdlog::warn("JPEG warning in {}: {}", path.string(), jpeg_warn);
                }
                cv::Mat img = cv::imread(path.string());
                if (img.empty()) {
                    spdlog::warn("Failed to read {}", path.string());
                    continue;
                }
                auto dets = eng.detect(img, 0.5f, 0.45f);
                if (dets.empty()) {
                    spdlog::warn("No face in {}", path.string());
                    continue;
                }
                const auto& det = *std::max_element(
                    dets.begin(), dets.end(),
                    [](const FaceDetection& a, const FaceDetection& b) { return a.score < b.score; });
                cv::Mat aligned = align_face(img, det.kps, 112);
                std::array<float, 512> feat{};
                if (!eng.extract(aligned, feat)) {
                    spdlog::warn("Feature extraction failed for {}", path.string());
                    continue;
                }
                local.push_back(GalleryEntry{path.stem().string(), feat});
            }
        });
    }

    for (auto& t : threads) t.join();

    size_t total = 0;
    for (const auto& v : locals) total += v.size();
    std::vector<GalleryEntry> merged;
    merged.reserve(total);
    for (auto& v : locals) {
        for (auto& e : v) {
            spdlog::info("Enrolled {}", e.name);
            merged.push_back(std::move(e));
        }
    }

    {
        std::lock_guard<std::mutex> lock(mtx_);
        entries_ = std::move(merged);
        feature_mat_.release();
        index_.reset();
    }
    rebuild_feature_mat();
    rebuild_faiss_index();
    pending_save_ = 0;
    return !entries_.empty();
}

bool Gallery::add_entry(const std::string& name,
                        const std::array<float, 512>& feat,
                        bool persist,
                        const std::string& bin_path) {
    std::lock_guard<std::mutex> lock(mtx_);
    entries_.push_back(GalleryEntry{name, feat});
    cv::Mat new_row(1, 512, CV_32F, const_cast<float*>(feat.data()));
    if (feature_mat_.empty()) {
        feature_mat_ = new_row.clone();
    } else {
        cv::vconcat(feature_mat_, new_row, feature_mat_);
    }
    if (!index_) {
        index_ = std::make_unique<faiss::IndexFlatIP>(512);
        if (!entries_.empty()) {
            std::vector<float> data(entries_.size() * 512);
            for (size_t i = 0; i < entries_.size(); ++i) {
                std::memcpy(data.data() + i * 512, entries_[i].feature.data(), sizeof(float) * 512);
            }
            index_->add(entries_.size(), data.data());
        }
    } else {
        index_->add(1, feat.data());
    }
    if (persist) {
        pending_save_++;
        if (pending_save_ >= 50) {
            const std::string& path = !bin_path.empty() ? bin_path : feature_bin_path_;
            if (!path.empty()) save_bin(path);
            pending_save_ = 0;
        }
    }
    return true;
}

void Gallery::rebuild_feature_mat() {
    if (entries_.empty()) {
        feature_mat_.release();
        return;
    }
    feature_mat_.create(static_cast<int>(entries_.size()), 512, CV_32F);
    for (size_t i = 0; i < entries_.size(); ++i) {
        std::memcpy(feature_mat_.ptr<float>(static_cast<int>(i)),
                    entries_[i].feature.data(),
                    sizeof(float) * 512);
    }
}

void Gallery::rebuild_faiss_index() {
    index_.reset();
    if (entries_.empty()) return;
    index_ = std::make_unique<faiss::IndexFlatIP>(512);
    std::vector<float> data(entries_.size() * 512);
    for (size_t i = 0; i < entries_.size(); ++i) {
        std::memcpy(data.data() + i * 512, entries_[i].feature.data(), sizeof(float) * 512);
    }
    index_->add(entries_.size(), data.data());
}
