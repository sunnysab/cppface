#include "engine.hpp"
#include "gallery.hpp"
#include "utils.hpp"

#include <atomic>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <thread>

#include <spdlog/spdlog.h>
#include <opencv2/core/utils/logger.hpp>

struct Options {
    std::vector<std::string> images;
    std::vector<std::string> videos;
    std::vector<std::string> rtsps;
    std::string faces_dir = "faces";
    std::string feature_bin = "faces/features.bin";
    std::string det_model = "models/insightface-openvino/antelopev2/scrfd_10g_bnkps.xml";
    std::string rec_model = "models/insightface-openvino/antelopev2/glintr100.xml";
    std::string pack = "antelopev2";
    float match_thresh = 0.45f;
    std::string dump_dir;
    int det_w = 640;
    int det_h = 640;
    size_t queue_cap = 5;
};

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
            opt.rtsps.push_back(argv[++i]);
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
    return !(opt.images.empty() && opt.videos.empty() && opt.rtsps.empty());
}

struct FrameItem {
    cv::Mat frame;
    int64_t idx;
};

struct DetItem {
    cv::Mat frame;
    std::vector<FaceDetection> dets;
    int64_t idx;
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

void run_stream(const std::string& uri,
                const std::string& kind,
                const Gallery& gallery,
                const Options& opt,
                const std::shared_ptr<ModelContext>& ctx) {
    Engine engine(ctx);
    cv::VideoCapture cap;
    auto reopen = [&]() -> bool {
        if (cap.isOpened()) cap.release();
        return cap.open(uri);
    };

    bool is_rtsp = (kind == "rtsp");
    if (!reopen()) {
        if (!is_rtsp) {
            spdlog::error("Failed to open {}", uri);
            return;
        }
        spdlog::warn("Initial RTSP open failed: {}, will retry.", uri);
    }

    size_t qcap = (kind == "rtsp") ? 1 : opt.queue_cap;
    BoundedQueue<FrameItem> frame_q(std::max<size_t>(1, qcap));
    BoundedQueue<DetItem> det_q(std::max<size_t>(1, qcap));
    std::atomic<bool> stop_capture{false};
    std::atomic<bool> stop_detect{false};
    std::atomic<bool> stop_recog{false};

    std::thread producer([&] {
        int64_t idx = 0;
        cv::Mat frame;
        while (true) {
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
                frame_q.push_drop(FrameItem{frame.clone(), idx++});
            } else {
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
        while (true) {
            auto item = frame_q.pop(stop_capture);
            if (!item) break;
            auto dets = engine.detect(item->frame, 0.5f, 0.45f);
            det_q.push_drop(DetItem{item->frame, std::move(dets), item->idx});
        }
        stop_detect.store(true);
        det_q.notify();
    });

    std::thread recognizer([&] {
        while (true) {
            auto item = det_q.pop(stop_detect);
            if (!item) break;
            for (const auto& det : item->dets) {
                cv::Mat aligned = align_face(item->frame, det.kps, 112);
                std::array<float, 512> feat{};
                if (!engine.extract(aligned, feat)) continue;
                auto [name, score] = gallery.query(feat, opt.match_thresh);
                if (!name.empty()) {
                    spdlog::info("[{}:{}] frame {} -> {} ({:.3f})", kind, uri, item->idx, name, score);
                }
            }
        }
        stop_recog.store(true);
    });

    producer.join();
    detector.join();
    recognizer.join();
    spdlog::info("Stream finished: {}", uri);
}

int main(int argc, char** argv) {
    spdlog::set_pattern("[%H:%M:%S] [%^%l%$] %v");
    // Silence OpenCV/FFmpeg console logs to keep stdout clean.
    // Support both env spellings seen in the wild.
    setenv("OPENCV_FFMPEG_LOGLEVEL", "quiet", 1);
    setenv("OPENCV_FFMPEG_LOG_LEVEL", "quiet", 1);
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_SILENT);
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        return 1;
    }

    if (opt.pack == "antelopev2") {
        opt.det_model = "models/insightface-openvino/antelopev2/scrfd_10g_bnkps.xml";
        opt.rec_model = "models/insightface-openvino/antelopev2/glintr100.xml";
    } else if (opt.pack == "buffalo_l") {
        opt.det_model = "models/insightface-openvino/buffalo_l/det_10g.xml";
        opt.rec_model = "models/insightface-openvino/buffalo_l/w600k_r50.xml";
    }
    // Keep per-pack feature cache to avoid mixing embeddings across model pairs.
    opt.feature_bin = opt.faces_dir + "/features_" + opt.pack + ".bin";

    auto model_ctx = std::make_shared<ModelContext>(opt.det_model, opt.rec_model, "CPU", opt.det_w, opt.det_h);
    Engine engine(model_ctx);
    Gallery gallery;
    if (!gallery.load_or_build(opt.faces_dir, opt.feature_bin, engine)) {
        spdlog::error("Failed to load or build gallery.");
        return 1;
    }
    spdlog::info("Gallery size: {}", gallery.size());

    for (const auto& img : opt.images) {
        process_image(img, engine, gallery, opt.match_thresh, opt);
    }

    std::vector<std::thread> workers;
    for (const auto& url : opt.rtsps) {
        workers.emplace_back([&, url] { run_stream(url, "rtsp", gallery, opt, model_ctx); });
    }
    for (const auto& vid : opt.videos) {
        workers.emplace_back([&, vid] { run_stream(vid, "video", gallery, opt, model_ctx); });
    }

    for (auto& th : workers) th.join();
    return 0;
}
