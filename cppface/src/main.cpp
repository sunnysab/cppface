#include "engine.hpp"
#include "gallery.hpp"
#include "db.hpp"
#include "utils.hpp"

#include <atomic>
#include <chrono>
#include <algorithm>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <ctime>
#include <iostream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <filesystem>
#include <thread>
#include <unordered_map>
#include <map>
#include <unordered_set>

#include <spdlog/spdlog.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/imgproc.hpp>

struct Options {
    std::vector<std::string> images;
    std::vector<std::string> videos;
    struct RtspEntry { std::string name; std::string uri; int x = 0; int y = 0; int w = 0; int h = 0; };
    std::vector<RtspEntry> rtsps;
    std::string faces_dir = "faces";
    std::string feature_bin = "faces/features.bin";
    std::string det_model = "models/insightface-openvino/antelopev2/scrfd_10g_bnkps.xml";
    std::string rec_model = "models/insightface-openvino/antelopev2/glintr100.xml";
    std::string pack = "antelopev2";
    float match_thresh = 0.45f;
    std::string dump_dir;
    int det_w = 640;
    int det_h = 640;
    size_t queue_cap = 20;
    std::string rtsp_config;
    std::string db_path = "faces/events.db";
    std::string image_log_dir = "image-log";
    std::string log_file = "monitor.log";
    float face_scale = 1.3f;
    float gamma = 0.6f;
    float gamma_thresh = 110.0f;
    bool use_clahe = true;
    double clahe_clip = 2.0;
    int clahe_grid = 8;
    float max_pitch = 45.0f;
    float track_high = 0.6f;
    float track_low = 0.3f;
    float track_iou = 0.3f;
    int track_ttl_ms = 2000;
    float quality_min = 60.0f;
    std::string ipm_path;
    cv::Mat ipm_H;
    cv::Mat ipm_H_inv;
    int ipm_w = 0;
    int ipm_h = 0;
    bool ipm_enabled = false;
};

namespace {
std::atomic<bool> g_stop_requested{false};
void handle_sigint(int) {
    g_stop_requested.store(true, std::memory_order_relaxed);
}
} // namespace

bool load_rtsp_config(const std::string& path, std::vector<Options::RtspEntry>& out) {
    std::ifstream fin(path);
    if (!fin) {
        spdlog::error("Failed to open rtsp config {}", path);
        return false;
    }
    std::string line;
    size_t added = 0;
    while (std::getline(fin, line)) {
        if (line.empty() || line[0] == '#') continue;
        // replace commas with spaces for easy tokenizing
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream iss(line);
        Options::RtspEntry e;
        iss >> e.name >> e.uri >> e.x >> e.y >> e.w >> e.h;
        if (e.name.empty() || e.uri.empty()) continue;
        out.push_back(e);
        added++;
    }
    spdlog::info("Loaded {} RTSP entries from {}", added, path);
    return added > 0;
}

bool load_homography(const std::string& path, cv::Mat& H) {
    std::ifstream fin(path);
    if (!fin) {
        spdlog::error("Failed to open ipm file {}", path);
        return false;
    }
    std::vector<double> vals;
    vals.reserve(9);
    double v = 0.0;
    while (fin >> v) {
        vals.push_back(v);
        if (vals.size() == 9) break;
    }
    if (vals.size() != 9) {
        spdlog::error("IPM file {} must contain 9 numbers", path);
        return false;
    }
    H = cv::Mat(3, 3, CV_64F);
    for (int i = 0; i < 9; ++i) {
        H.at<double>(i / 3, i % 3) = vals[i];
    }
    return true;
}

uint64_t init_unknown_counter(const std::string& faces_dir) {
    uint64_t max_id = 0;
    if (std::filesystem::exists(faces_dir)) {
        for (auto& p : std::filesystem::directory_iterator(faces_dir)) {
            if (!p.is_regular_file()) continue;
            auto stem = p.path().stem().string();
            const std::string prefix = "unknown_";
            if (stem.rfind(prefix, 0) == 0) {
                std::string num = stem.substr(prefix.size());
                try {
                    max_id = std::max<uint64_t>(max_id, std::stoull(num));
                } catch (...) {
                }
            }
        }
    }
    return max_id + 1;
}

float sharpness_score(const cv::Mat& bgr) {
    if (bgr.empty()) return 0.f;
    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    cv::Mat lap;
    cv::Laplacian(gray, lap, CV_32F);
    cv::Scalar mean, stddev;
    cv::meanStdDev(lap, mean, stddev);
    return static_cast<float>(stddev[0] * stddev[0]);
}

cv::Mat expanded_crop(const cv::Mat& frame, const cv::Rect2f& bbox, float scale = 2.0f) {
    cv::Rect2f rect = bbox;
    float cx = rect.x + rect.width * 0.5f;
    float cy = rect.y + rect.height * 0.5f;
    float w = rect.width * scale;
    float h = rect.height * scale;
    cv::Rect roi(static_cast<int>(cx - w * 0.5f),
                 static_cast<int>(cy - h * 0.5f),
                 static_cast<int>(w),
                 static_cast<int>(h));
    roi &= cv::Rect(0, 0, frame.cols, frame.rows);
    if (roi.width <= 0 || roi.height <= 0) return cv::Mat();
    return frame(roi).clone();
}

cv::Rect expanded_rect(const cv::Rect2f& bbox, float scale, const cv::Size& size) {
    cv::Rect2f rect = bbox;
    float cx = rect.x + rect.width * 0.5f;
    float cy = rect.y + rect.height * 0.5f;
    float w = rect.width * scale;
    float h = rect.height * scale;
    cv::Rect roi(static_cast<int>(cx - w * 0.5f),
                 static_cast<int>(cy - h * 0.5f),
                 static_cast<int>(w),
                 static_cast<int>(h));
    roi &= cv::Rect(0, 0, size.width, size.height);
    return roi;
}

float iou_rect(const cv::Rect2f& a, const cv::Rect2f& b) {
    float xx1 = std::max(a.x, b.x);
    float yy1 = std::max(a.y, b.y);
    float xx2 = std::min(a.br().x, b.br().x);
    float yy2 = std::min(a.br().y, b.br().y);
    float w = std::max(0.0f, xx2 - xx1);
    float h = std::max(0.0f, yy2 - yy1);
    float inter = w * h;
    float u = a.area() + b.area() - inter + 1e-6f;
    return inter / u;
}

bool parse_args(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_value = [&](const std::string& flag) {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                return false;
            }
            return true;
        };
        if (arg == "--image" && need_value(arg)) {
            opt.images.push_back(argv[++i]);
        } else if (arg == "--video" && need_value(arg)) {
            opt.videos.push_back(argv[++i]);
        } else if (arg == "--rtsp" && need_value(arg)) {
            std::string uri = argv[++i];
            opt.rtsps.push_back(Options::RtspEntry{uri, uri});
        } else if (arg == "--rtsp-config" && need_value(arg)) {
            opt.rtsp_config = argv[++i];
        } else if (arg == "--faces" && need_value(arg)) {
            opt.faces_dir = argv[++i];
            opt.feature_bin = opt.faces_dir + "/features.bin";
        } else if (arg == "--det-model" && need_value(arg)) {
            opt.det_model = argv[++i];
        } else if (arg == "--rec-model" && need_value(arg)) {
            opt.rec_model = argv[++i];
        } else if (arg == "--pack" && need_value(arg)) {
            opt.pack = argv[++i];
        } else if (arg == "--threshold" && need_value(arg)) {
            opt.match_thresh = std::stof(argv[++i]);
        } else if (arg == "--det-size" && need_value(arg)) {
            std::string s = argv[++i];
            char sep = s.find('x') != std::string::npos ? 'x' : ',';
            auto pos = s.find(sep);
            if (pos == std::string::npos) return false;
            opt.det_w = std::stoi(s.substr(0, pos));
            opt.det_h = std::stoi(s.substr(pos + 1));
        } else if (arg == "--queue" && need_value(arg)) {
            opt.queue_cap = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (arg == "--dump-dir" && need_value(arg)) {
            opt.dump_dir = argv[++i];
        } else if (arg == "--db" && need_value(arg)) {
            opt.db_path = argv[++i];
        } else if (arg == "--face-scale" && need_value(arg)) {
            opt.face_scale = std::stof(argv[++i]);
        } else if (arg == "--gamma" && need_value(arg)) {
            opt.gamma = std::stof(argv[++i]);
        } else if (arg == "--gamma-thresh" && need_value(arg)) {
            opt.gamma_thresh = std::stof(argv[++i]);
        } else if (arg == "--clahe") {
            opt.use_clahe = true;
        } else if (arg == "--no-clahe") {
            opt.use_clahe = false;
        } else if (arg == "--clahe-clip" && need_value(arg)) {
            opt.clahe_clip = std::stod(argv[++i]);
        } else if (arg == "--clahe-grid" && need_value(arg)) {
            opt.clahe_grid = std::stoi(argv[++i]);
        } else if (arg == "--max-pitch" && need_value(arg)) {
            opt.max_pitch = std::stof(argv[++i]);
        } else if (arg == "--track-high" && need_value(arg)) {
            opt.track_high = std::stof(argv[++i]);
        } else if (arg == "--track-low" && need_value(arg)) {
            opt.track_low = std::stof(argv[++i]);
        } else if (arg == "--track-iou" && need_value(arg)) {
            opt.track_iou = std::stof(argv[++i]);
        } else if (arg == "--track-ttl" && need_value(arg)) {
            opt.track_ttl_ms = std::stoi(argv[++i]);
        } else if (arg == "--quality-min" && need_value(arg)) {
            opt.quality_min = std::stof(argv[++i]);
        } else if (arg == "--image-log" && need_value(arg)) {
            opt.image_log_dir = argv[++i];
        } else if (arg == "--log-file" && need_value(arg)) {
            opt.log_file = argv[++i];
        } else if (arg == "--ipm" && need_value(arg)) {
            opt.ipm_path = argv[++i];
        } else if (arg == "--ipm-size" && need_value(arg)) {
            std::string s = argv[++i];
            char sep = s.find('x') != std::string::npos ? 'x' : ',';
            auto pos = s.find(sep);
            if (pos == std::string::npos) return false;
            opt.ipm_w = std::stoi(s.substr(0, pos));
            opt.ipm_h = std::stoi(s.substr(pos + 1));
        } else if (arg == "--log-level" && need_value(arg)) {
            std::string lvl = argv[++i];
            if (lvl == "debug") spdlog::set_level(spdlog::level::debug);
            else if (lvl == "info") spdlog::set_level(spdlog::level::info);
            else if (lvl == "warn") spdlog::set_level(spdlog::level::warn);
            else if (lvl == "error") spdlog::set_level(spdlog::level::err);
        } else if (arg == "-h" || arg == "--help") {
            std::cout << "monitor --image path --video path --rtsp url\n"
                         "Options:\n"
                         "  --faces DIR         Faces directory (default faces)\n"
                         "  --rtsp-config PATH  Text file with 'name uri [x y w h]' per line\n"
                         "  --db PATH           SQLite database path (default faces/events.db)\n"
                         "  --image-log DIR     Save full frames with detections (default image-log)\n"
                         "  --log-file PATH     Also write logs to file (default monitor.log)\n"
                         "  --face-scale FLOAT  Expand face crop ratio (default 1.3)\n"
                         "  --gamma FLOAT       Gamma correction (default 0.6, 0 to disable)\n"
                         "  --gamma-thresh VAL  Apply gamma when mean luma < VAL (default 110)\n"
                         "  --clahe             Enable CLAHE (default on)\n"
                         "  --no-clahe          Disable CLAHE\n"
                         "  --clahe-clip VAL    CLAHE clip limit (default 2.0)\n"
                         "  --clahe-grid N      CLAHE grid size (default 8)\n"
                         "  --max-pitch DEG     Skip recognition above this pitch (default 45)\n"
                         "  --track-high FLOAT  High conf threshold (default 0.6)\n"
                         "  --track-low FLOAT   Low conf threshold (default 0.3)\n"
                         "  --track-iou FLOAT   IOU threshold (default 0.3)\n"
                         "  --track-ttl MS      Track stale timeout in ms (default 2000)\n"
                         "  --quality-min VAL   Min quality to accept best frame (default 60)\n"
                         "  --ipm PATH          3x3 homography file for inverse perspective mapping\n"
                         "  --ipm-size WxH      Output size for IPM warp (default: input size)\n"
                         "  --pack NAME         Model pack: antelopev2 | buffalo_l (sets det/rec)\n"
                         "  --det-model PATH    Detector model xml\n"
                         "  --rec-model PATH    Recognition model xml\n"
                         "  --threshold FLOAT   Cosine threshold (default 0.45)\n"
                         "  --det-size WxH      Detector input (default 640x640)\n"
                         "  --queue N           Queue capacity (default 5)\n";
            return false;
        } else {
            std::cerr << "Unknown arg: " << arg << "\n";
            return false;
        }
    }
    if (!opt.rtsp_config.empty()) load_rtsp_config(opt.rtsp_config, opt.rtsps);
    if (!opt.ipm_path.empty()) {
        if (!load_homography(opt.ipm_path, opt.ipm_H)) return false;
        opt.ipm_H_inv = opt.ipm_H.inv();
        opt.ipm_enabled = true;
        if (opt.ipm_w < 1 || opt.ipm_h < 1) {
            opt.ipm_w = 0;
            opt.ipm_h = 0;
        }
    }
    return !(opt.images.empty() && opt.videos.empty() && opt.rtsps.empty());
}

struct FrameItem {
    cv::Mat frame;
    int64_t idx;
    std::chrono::steady_clock::time_point ts_read;
};

struct DetItem {
    cv::Mat frame;
    std::vector<FaceDetection> dets;
    int64_t idx;
};

struct TrackState {
    cv::Rect2f bbox;
    std::array<cv::Point2f, 5> kps{};
    float det_score = 0.0f;
    float best_quality = 0.0f;
    FaceDetection best_det{};
    cv::Mat best_frame;
    int64_t best_frame_idx = 0;
    bool has_best = false;
    std::chrono::steady_clock::time_point last_seen;
};

void process_image(const std::string& path, Engine& engine, const Gallery& gallery, float thresh, const Options& opt) {
    cv::Mat img = cv::imread(path);
    if (img.empty()) {
        spdlog::error("Failed to read {}", path);
        return;
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    auto dets = engine.detect(img, 0.5f, 0.45f);
    auto t1 = std::chrono::high_resolution_clock::now();
    double det_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (dets.empty()) {
        spdlog::warn("No face in {}", path);
        return;
    }
    int face_idx = 0;
    for (const auto& det : dets) {
        if (!opt.dump_dir.empty()) {
            cv::Rect box = det.bbox & cv::Rect2f(0, 0, img.cols, img.rows);
            if (box.width > 0 && box.height > 0) {
                cv::Mat crop = img(box).clone();
                cv::imwrite(opt.dump_dir + "/crop_" + std::to_string(face_idx) + ".jpg", crop);
            }
        }
        cv::Mat aligned = align_face(img, det.kps, 112);
        if (!opt.dump_dir.empty()) {
            std::string fname = opt.dump_dir + "/aligned_" + std::to_string(face_idx) + ".jpg";
            cv::imwrite(fname, aligned);

            cv::Mat vis = img.clone();
            cv::rectangle(vis, det.bbox, cv::Scalar(0, 255, 0), 2);
            for (auto& p : det.kps) cv::circle(vis, p, 2, cv::Scalar(0, 0, 255), -1);
            std::string fvis = opt.dump_dir + "/vis_" + std::to_string(face_idx) + ".jpg";
            cv::imwrite(fvis, vis);
        }
        std::array<float, 512> feat{};
        auto t2 = std::chrono::high_resolution_clock::now();
        if (!engine.extract(aligned, feat)) continue;
        auto t3 = std::chrono::high_resolution_clock::now();
        double rec_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        auto [name, score] = gallery.query(feat, thresh);
        if (!name.empty()) {
            spdlog::info("[IMG] {} face#{} -> {} ({:.3f}) | det {:.1f} ms, rec {:.1f} ms", path, face_idx, name, score, det_ms, rec_ms);
        } else {
            spdlog::info("[IMG] {} face#{} -> unknown (best {:.3f}) | det {:.1f} ms, rec {:.1f} ms", path, face_idx, score, det_ms, rec_ms);
        }
        face_idx++;
    }
}

std::string now_iso8601() {
    auto now = std::chrono::system_clock::now();
    std::time_t t = std::chrono::system_clock::to_time_t(now);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S%z", std::localtime(&t));
    return std::string(buf);
}

void run_stream(const std::string& uri,
                const std::string& stream_name,
                const std::string& kind,
                Gallery& gallery,
                const Options& opt,
                const std::shared_ptr<ModelContext>& ctx,
                const std::shared_ptr<EventDB>& db,
                std::atomic<uint64_t>& unknown_counter,
                std::unordered_map<std::string, float>& best_sharpness,
                std::mutex& best_mtx,
                const Options::RtspEntry* roi_cfg,
    std::atomic<uint64_t>& produced_total,
    std::atomic<uint64_t>& detected_total,
    std::atomic<uint64_t>& faces_total,
    std::atomic<uint64_t>& kept_faces_total,
    std::atomic<uint64_t>& dropped_read_total,
    std::atomic<uint64_t>& dropped_det_total,
    std::atomic<uint64_t>& latency_ns_total_global,
    std::atomic<uint64_t>& latency_count_global,
    std::atomic<uint64_t>& last_latency_ns_global) {
    Engine engine(ctx);
    cv::VideoCapture cap;
    auto reopen = [&]() -> bool {
        if (cap.isOpened()) cap.release();
        bool ok = cap.open(uri);
        if (ok && kind == "rtsp") {
            cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
        }
        return ok;
    };

    bool is_rtsp = (kind == "rtsp");
    if (!reopen()) {
        if (!is_rtsp) {
            spdlog::error("Failed to open {}", uri);
            return;
        }
        spdlog::warn("Initial RTSP open failed: {}, will retry.", uri);
    }

    size_t qcap = std::max<size_t>(1, opt.queue_cap);
    BoundedQueue<FrameItem> frame_q(qcap);
    BoundedQueue<DetItem> det_q(qcap);
    std::atomic<bool> stop_capture{false};
    std::atomic<bool> stop_detect{false};
    std::atomic<bool> stop_recog{false};
    std::atomic<uint64_t> produced{0}, detected{0}, faces_done{0};
    std::atomic<uint64_t> kept_faces{0};
    std::atomic<uint64_t> dropped_read{0}, dropped_det{0};
    std::unordered_map<int, TrackState> tracks;
    int next_track_id = 1;
    auto stop_requested = [] { return g_stop_requested.load(std::memory_order_relaxed); };

    double total_frames = (kind == "video") ? cap.get(cv::CAP_PROP_FRAME_COUNT) : 0.0;
    std::atomic<int> last_progress{-1};

    std::thread producer([&] {
        int64_t idx = 0;
        cv::Mat frame;
        while (true) {
            if (stop_requested()) break;
            if (!cap.isOpened()) {
                if (is_rtsp) {
                    if (!reopen()) {
                        std::this_thread::sleep_for(std::chrono::seconds(1));
                        continue;
                    }
                    spdlog::info("RTSP reconnected: {}", uri);
                } else {
                    break;
                }
            }

            if (cap.read(frame)) {
                if (stop_requested()) break;
                if (roi_cfg && roi_cfg->w > 0 && roi_cfg->h > 0) {
                    cv::Rect roi(roi_cfg->x, roi_cfg->y, roi_cfg->w, roi_cfg->h);
                    roi &= cv::Rect(0, 0, frame.cols, frame.rows);
                    if (roi.width > 0 && roi.height > 0) {
                        frame = frame(roi).clone();
                    }
                }
                frame_q.push_drop(FrameItem{frame.clone(), idx++, std::chrono::steady_clock::now()}, &dropped_read);
                produced.fetch_add(1, std::memory_order_relaxed);
                produced_total.fetch_add(1, std::memory_order_relaxed);
                if (kind == "video" && total_frames > 0) {
                    int progress = static_cast<int>((static_cast<double>(idx) / total_frames) * 100.0);
                    int prev = last_progress.load();
                    if (progress / 5 > prev / 5) {
                        last_progress.store(progress);
                        spdlog::info("[video:{}] progress {}%", stream_name, progress);
                    }
                }
            } else {
                if (stop_requested()) break;
                if (is_rtsp) {
                    spdlog::warn("RTSP read failed, reconnecting: {}", uri);
                    cap.release();
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                    continue;
                } else {
                    break;
                }
            }
        }
        stop_capture.store(true);
        frame_q.notify();
        det_q.notify();
    });

    std::thread detector([&] {
        const float base_quality_thresh = opt.quality_min;
        while (true) {
            if (stop_requested()) break;
            auto item = frame_q.pop(stop_capture);
            if (!item) break;
            auto now = std::chrono::steady_clock::now();
            auto age_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - item->ts_read).count();
            latency_ns_total_global.fetch_add(static_cast<uint64_t>(age_ns), std::memory_order_relaxed);
            latency_count_global.fetch_add(1, std::memory_order_relaxed);
            cv::Mat det_frame = item->frame;
            if (opt.ipm_enabled) {
                cv::Size out_size = (opt.ipm_w > 0 && opt.ipm_h > 0)
                    ? cv::Size(opt.ipm_w, opt.ipm_h)
                    : item->frame.size();
                cv::warpPerspective(item->frame, det_frame, opt.ipm_H, out_size,
                                    cv::INTER_LINEAR, cv::BORDER_REPLICATE);
            }
            auto dets = engine.detect(det_frame, 0.6f, 0.45f);
            if (opt.ipm_enabled && !dets.empty()) {
                for (auto& det : dets) {
                    std::vector<cv::Point2f> kps(det.kps.begin(), det.kps.end());
                    std::vector<cv::Point2f> kps_out;
                    cv::perspectiveTransform(kps, kps_out, opt.ipm_H_inv);
                    for (size_t i = 0; i < det.kps.size(); ++i) det.kps[i] = kps_out[i];

                    std::vector<cv::Point2f> corners{
                        det.bbox.tl(),
                        cv::Point2f(det.bbox.x + det.bbox.width, det.bbox.y),
                        det.bbox.br(),
                        cv::Point2f(det.bbox.x, det.bbox.y + det.bbox.height)
                    };
                    std::vector<cv::Point2f> corners_out;
                    cv::perspectiveTransform(corners, corners_out, opt.ipm_H_inv);
                    float min_x = corners_out[0].x, max_x = corners_out[0].x;
                    float min_y = corners_out[0].y, max_y = corners_out[0].y;
                    for (const auto& p : corners_out) {
                        min_x = std::min(min_x, p.x);
                        max_x = std::max(max_x, p.x);
                        min_y = std::min(min_y, p.y);
                        max_y = std::max(max_y, p.y);
                    }
                    det.bbox = cv::Rect2f(cv::Point2f(min_x, min_y),
                                          cv::Point2f(max_x, max_y));
                }
            }
            last_latency_ns_global.store(static_cast<uint64_t>(age_ns), std::memory_order_relaxed);
            if (dets.empty()) continue;

            std::vector<FaceDetection> high_dets;
            std::vector<FaceDetection> low_dets;
            high_dets.reserve(dets.size());
            low_dets.reserve(dets.size());

            for (auto& det : dets) {
                cv::Rect2f clipped = det.bbox & cv::Rect2f(0, 0, item->frame.cols, item->frame.rows);
                if (clipped.width <= 20 || clipped.height <= 20) continue;
                if (is_face_on_border(clipped, item->frame.cols, item->frame.rows)) continue;
                det.bbox = clipped;
                if (det.score >= opt.track_high) high_dets.push_back(det);
                else if (det.score >= opt.track_low) low_dets.push_back(det);
            }

            if (high_dets.empty() && low_dets.empty()) continue;

            const auto ttl = std::chrono::milliseconds(opt.track_ttl_ms);
            std::unordered_set<int> used;
            used.reserve(tracks.size());

            auto assign_track = [&](const FaceDetection& det) -> int {
                int matched_id = -1;
                float best_iou = 0.0f;
                for (auto& kv : tracks) {
                    int id = kv.first;
                    if (used.find(id) != used.end()) continue;
                    if (now - kv.second.last_seen > ttl) continue;
                    float iou = iou_rect(det.bbox, kv.second.bbox);
                    if (iou > opt.track_iou && iou > best_iou) {
                        best_iou = iou;
                        matched_id = id;
                    }
                }
                return matched_id;
            };

            auto update_track = [&](int id, const FaceDetection& det) {
                TrackState& st = tracks[id];
                st.bbox = det.bbox;
                st.kps = det.kps;
                st.det_score = det.score;
                st.last_seen = now;

                cv::Rect box = det.bbox;
                if (box.width <= 0 || box.height <= 0) return;
                cv::Mat roi = item->frame(box);
                float sharp = sharpness_score(roi);
                float pose_score = calculate_pose_score(det.kps);
                float pitch_deg = estimate_pitch_deg(det.kps);
                float pitch_score = std::clamp(1.0f - pitch_deg / std::max(1.0f, opt.max_pitch), 0.0f, 1.0f);
                float size_score = std::min(1.0f, std::min(box.width, box.height) / 112.0f);
                float quality = sharp * pose_score * pitch_score * (0.5f + size_score * 0.5f);
                bool eligible = (pose_score >= 0.4f && pitch_deg <= opt.max_pitch);
                if (eligible && quality >= base_quality_thresh && quality > st.best_quality) {
                    st.best_quality = quality;
                    st.best_det = det;
                    st.best_frame = item->frame.clone();
                    st.best_frame_idx = item->idx;
                    st.has_best = true;
                }
            };

            for (auto& det : high_dets) {
                int id = assign_track(det);
                if (id == -1) {
                    id = next_track_id++;
                }
                used.insert(id);
                update_track(id, det);
            }
            for (auto& det : low_dets) {
                int id = assign_track(det);
                if (id != -1) {
                    used.insert(id);
                    update_track(id, det);
                }
            }

            for (auto it = tracks.begin(); it != tracks.end(); ) {
                if (now - it->second.last_seen > ttl) {
                    if (it->second.has_best) {
                        std::vector<FaceDetection> out;
                        out.push_back(it->second.best_det);
                        if (!opt.image_log_dir.empty()) {
                            std::filesystem::create_directories(opt.image_log_dir);
                            std::string fname = opt.image_log_dir + "/" + stream_name + "_t" +
                                std::to_string(it->first) + "_f" + std::to_string(it->second.best_frame_idx) + ".jpg";
                            cv::imwrite(fname, it->second.best_frame);
                        }
                        det_q.push_drop(DetItem{it->second.best_frame, std::move(out), it->second.best_frame_idx}, &dropped_det);
                        detected.fetch_add(1, std::memory_order_relaxed);
                        detected_total.fetch_add(1, std::memory_order_relaxed);
                        kept_faces.fetch_add(1, std::memory_order_relaxed);
                        kept_faces_total.fetch_add(1, std::memory_order_relaxed);
                    }
                    it = tracks.erase(it);
                } else {
                    ++it;
                }
            }
        }
        stop_detect.store(true);
        det_q.notify();
    });

    std::thread recognizer([&] {
        while (true) {
            if (stop_requested()) break;
            auto item = det_q.pop(stop_detect);
            if (!item) break;
            for (const auto& det : item->dets) {
                float pitch_deg = estimate_pitch_deg(det.kps);
                if (pitch_deg > opt.max_pitch) continue;
                cv::Rect face_roi = expanded_rect(det.bbox, opt.face_scale, item->frame.size());
                if (face_roi.width <= 0 || face_roi.height <= 0) continue;
                cv::Mat face = item->frame(face_roi).clone();
                std::array<cv::Point2f, 5> adj_kps = det.kps;
                for (auto& p : adj_kps) {
                    p.x -= static_cast<float>(face_roi.x);
                    p.y -= static_cast<float>(face_roi.y);
                }
                cv::Mat enhanced = enhance_face_roi(
                    face,
                    opt.gamma,
                    opt.gamma_thresh,
                    opt.use_clahe,
                    opt.clahe_clip,
                    cv::Size(opt.clahe_grid, opt.clahe_grid));
                if (enhanced.empty()) continue;
                auto weights = landmark_weights_for_pitch(pitch_deg);
                cv::Mat aligned = align_face_weighted(enhanced, adj_kps, weights, 112);
                std::array<float, 512> feat{};
                if (!engine.extract(aligned, feat)) continue;
                auto [name, score] = gallery.query(feat, opt.match_thresh);
                faces_done.fetch_add(1, std::memory_order_relaxed);
                faces_total.fetch_add(1, std::memory_order_relaxed);

                std::string image_path;
                if (name.empty()) {
                    uint64_t id = unknown_counter.fetch_add(1);
                    name = "unknown_" + std::to_string(id);
                    image_path = opt.faces_dir + "/" + name + ".jpg";
                    cv::Mat big = expanded_crop(item->frame, det.bbox, 2.0f);
                    float sharp = sharpness_score(aligned);
                    {
                        std::lock_guard<std::mutex> lk(best_mtx);
                        best_sharpness[name] = sharp;
                    }
                    if (!big.empty()) cv::imwrite(image_path, big);
                    gallery.add_entry(name, feat, true, opt.feature_bin);
                    spdlog::info("[{}:{}] frame {} -> new {} (det {:.3f}, sim {:.3f})", kind, stream_name, item->idx, name, det.score, score);
                } else {
                    float sharp = sharpness_score(aligned);
                    bool save_face = false;
                    {
                        std::lock_guard<std::mutex> lk(best_mtx);
                        auto it = best_sharpness.find(name);
                        if (it == best_sharpness.end() || sharp > it->second) {
                            it = best_sharpness.insert_or_assign(name, sharp).first;
                            save_face = true;
                        }
                    }
                    if (save_face) {
                        image_path = opt.faces_dir + "/" + name + ".jpg";
                        cv::Mat big = expanded_crop(item->frame, det.bbox, 2.0f);
                        if (!big.empty()) cv::imwrite(image_path, big);
                        gallery.add_entry(name, feat, true, opt.feature_bin);
                        spdlog::info("[{}:{}] frame {} -> {} (det {:.3f}, sim {:.3f}, updated best sharpness {:.1f})", kind, stream_name, item->idx, name, det.score, score, sharp);
                    } else {
                        spdlog::info("[{}:{}] frame {} -> {} (det {:.3f}, sim {:.3f})", kind, stream_name, item->idx, name, det.score, score);
                    }
                }

                if (db) {
                    db->log_event(name, stream_name, image_path, now_iso8601());
                }
            }
        }
        stop_recog.store(true);
    });

    std::thread stop_watcher([&] {
        while (!stop_requested()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        stop_capture.store(true);
        stop_detect.store(true);
        stop_recog.store(true);
        frame_q.notify();
        det_q.notify();
    });

    producer.join();
    detector.join();
    recognizer.join();
    if (stop_watcher.joinable()) stop_watcher.join();
    spdlog::info("Stream finished: {}", uri);
}

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_sigint);
    // Silence OpenCV/FFmpeg console logs to keep stdout clean.
    // Support both env spellings seen in the wild.
    setenv("OPENCV_FFMPEG_LOGLEVEL", "quiet", 1);
    setenv("OPENCV_FFMPEG_LOG_LEVEL", "quiet", 1);
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_SILENT);
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        return 1;
    }
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    auto file_sink = std::make_shared<spdlog::sinks::basic_file_sink_mt>(opt.log_file, true);
    std::vector<spdlog::sink_ptr> sinks{console_sink, file_sink};
    auto logger = std::make_shared<spdlog::logger>("multi", sinks.begin(), sinks.end());
    spdlog::set_default_logger(logger);
    spdlog::set_pattern("[%H:%M:%S] [%^%l%$] %v");

    if (opt.pack == "antelopev2") {
        opt.det_model = "models/insightface-openvino/antelopev2/scrfd_10g_bnkps.xml";
        opt.rec_model = "models/insightface-openvino/antelopev2/glintr100.xml";
    } else if (opt.pack == "buffalo_l") {
        opt.det_model = "models/insightface-openvino/buffalo_l/det_10g.xml";
        opt.rec_model = "models/insightface-openvino/buffalo_l/w600k_r50.xml";
    }
    // Keep per-pack feature cache to avoid mixing embeddings across model pairs.
    opt.feature_bin = opt.faces_dir + "/features_" + opt.pack + ".bin";
    std::filesystem::create_directories(opt.faces_dir);
    std::filesystem::create_directories(opt.image_log_dir);

    auto model_ctx = std::make_shared<ModelContext>(opt.det_model, opt.rec_model, "CPU", opt.det_w, opt.det_h);
    Engine engine(model_ctx);
    Gallery gallery;
    // Prefer cached bin; fallback to recursive rebuild if missing.
    if (!gallery.load_or_build(opt.faces_dir, opt.feature_bin, engine)) {
        spdlog::error("Failed to load or build gallery.");
        return 1;
    }
    std::atomic<uint64_t> unknown_counter{init_unknown_counter(opt.faces_dir)};
    std::unordered_map<std::string, float> best_sharpness;
    std::mutex best_mtx;

    std::filesystem::create_directories(opt.faces_dir);
    auto event_db = std::make_shared<EventDB>();
    event_db->open(opt.db_path);
    spdlog::info("Gallery size: {}", gallery.size());

    std::atomic<uint64_t> produced_total{0}, detected_total{0}, faces_total{0}, kept_faces_total{0};
    std::atomic<uint64_t> dropped_read_total{0}, dropped_det_total{0};
    std::atomic<uint64_t> latency_ns_total_global{0}, latency_count_global{0};
    std::atomic<uint64_t> last_latency_ns_global{0};

    for (const auto& img : opt.images) {
        process_image(img, engine, gallery, opt.match_thresh, opt);
    }

    std::atomic<bool> stop_global{false};
    std::thread global_stats([&] {
        using clk = std::chrono::steady_clock;
        struct Sample {
            double secs;
            uint64_t p, d, f, dr, dd, lat_ns, lat_cnt, last_lat;
        };
        std::deque<Sample> win;
        const double window_sec = 5.0;
        auto last_t = clk::now();
        while (!stop_global.load() && !g_stop_requested.load(std::memory_order_relaxed)) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            auto now = clk::now();
            double secs = std::chrono::duration<double>(now - last_t).count();
            last_t = now;
            uint64_t p = produced_total.load();
            uint64_t d = detected_total.load();
            uint64_t f = faces_total.load();
            uint64_t dr = dropped_read_total.load();
            uint64_t dd = dropped_det_total.load();
            uint64_t lat_ns = latency_ns_total_global.load();
            uint64_t lat_cnt = latency_count_global.load();
            uint64_t last_lat = last_latency_ns_global.load();
            win.push_back({secs, p, d, f, dr, dd, lat_ns, lat_cnt, last_lat});
            double acc_s = 0;
            while (win.size() > 1 && acc_s + win.front().secs > window_sec) {
                acc_s += win.front().secs;
                win.pop_front();
            }
            double sum_s = 0, rp=0, rd=0, rf=0, rdr=0, rdd=0;
            double avg_latency_ms = 0.0;
            double inst_latency_ms = last_lat / 1e6;
            if (win.size() >= 2) {
                const auto& first = win.front();
                const auto& last = win.back();
                double span = 0;
                for (auto& s : win) span += s.secs;
                sum_s = span;
                rp = (last.p - first.p) / span;
                rd = (last.d - first.d) / span;
                rf = (last.f - first.f) / span;
                rdr = (last.dr - first.dr) / span;
                rdd = (last.dd - first.dd) / span;
                auto lat_delta_ns = last.lat_ns - first.lat_ns;
                auto lat_delta_cnt = last.lat_cnt - first.lat_cnt;
                if (lat_delta_cnt > 0) avg_latency_ms = (lat_delta_ns / 1e6) / lat_delta_cnt;
            }
            std::cout << "\r[perf:all] read " << std::fixed << std::setprecision(1)
                      << rp << "/s (drop " << rdr << "/s) det " << rd
                      << "/s (drop " << rdd << "/s) faces " << rf << "/s avg-lat "
                      << std::setprecision(1) << avg_latency_ms << " ms inst "
                      << std::setprecision(1) << inst_latency_ms << " ms            " << std::flush;
        }
        std::cout << std::endl;
    });

    std::vector<std::thread> workers;
    for (const auto& rt : opt.rtsps) {
        workers.emplace_back([&, rt] { run_stream(rt.uri, rt.name, "rtsp", gallery, opt, model_ctx, event_db, unknown_counter, best_sharpness, best_mtx, &rt, produced_total, detected_total, faces_total, kept_faces_total, dropped_read_total, dropped_det_total, latency_ns_total_global, latency_count_global, last_latency_ns_global); });
    }
    for (const auto& vid : opt.videos) {
        workers.emplace_back([&, vid] { run_stream(vid, vid, "video", gallery, opt, model_ctx, event_db, unknown_counter, best_sharpness, best_mtx, nullptr, produced_total, detected_total, faces_total, kept_faces_total, dropped_read_total, dropped_det_total, latency_ns_total_global, latency_count_global, last_latency_ns_global); });
    }

    for (auto& th : workers) th.join();
    stop_global.store(true);
    if (global_stats.joinable()) global_stats.join();
    return 0;
}
