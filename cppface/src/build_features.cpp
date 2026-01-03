#include "engine.hpp"
#include "gallery.hpp"

#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <spdlog/spdlog.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>

struct Options {
    std::string faces_dir = "faces";
    std::string feature_bin;
    std::string det_model = "models/insightface-openvino/antelopev2/scrfd_10g_bnkps.xml";
    std::string rec_model = "models/insightface-openvino/antelopev2/glintr100.xml";
    std::string pack = "antelopev2";
    int det_w = 640;
    int det_h = 640;
    size_t threads = 0;
    int streams = 0;
    std::string log_file;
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
        if (arg == "--faces" && need_value(arg)) {
            opt.faces_dir = argv[++i];
        } else if (arg == "--bin" && need_value(arg)) {
            opt.feature_bin = argv[++i];
        } else if (arg == "--pack" && need_value(arg)) {
            opt.pack = argv[++i];
        } else if (arg == "--det-model" && need_value(arg)) {
            opt.det_model = argv[++i];
        } else if (arg == "--rec-model" && need_value(arg)) {
            opt.rec_model = argv[++i];
        } else if (arg == "--det-size" && need_value(arg)) {
            std::string s = argv[++i];
            char sep = s.find('x') != std::string::npos ? 'x' : ',';
            auto pos = s.find(sep);
            if (pos == std::string::npos) return false;
            opt.det_w = std::stoi(s.substr(0, pos));
            opt.det_h = std::stoi(s.substr(pos + 1));
        } else if (arg == "--threads" && need_value(arg)) {
            opt.threads = static_cast<size_t>(std::stoul(argv[++i]));
        } else if (arg == "--streams" && need_value(arg)) {
            opt.streams = std::stoi(argv[++i]);
        } else if (arg == "--log-file" && need_value(arg)) {
            opt.log_file = argv[++i];
        } else if (arg == "--log-level" && need_value(arg)) {
            std::string lvl = argv[++i];
            if (lvl == "debug") spdlog::set_level(spdlog::level::debug);
            else if (lvl == "info") spdlog::set_level(spdlog::level::info);
            else if (lvl == "warn") spdlog::set_level(spdlog::level::warn);
            else if (lvl == "error") spdlog::set_level(spdlog::level::err);
        } else if (arg == "-h" || arg == "--help") {
            std::cout << "build_features --faces DIR [options]\n"
                         "Options:\n"
                         "  --faces DIR         Faces directory (default faces)\n"
                         "  --bin PATH          Output feature bin (default faces/features_<pack>.bin)\n"
                         "  --pack NAME         Model pack: antelopev2 | buffalo_l\n"
                         "  --det-model PATH    Detector model xml\n"
                         "  --rec-model PATH    Recognition model xml\n"
                         "  --det-size WxH      Detector input (default 640x640)\n"
                         "  --threads N         Worker threads (default: CPU cores)\n"
                         "  --streams N         OpenVINO streams (default: threads)\n"
                         "  --log-file PATH     Also write logs to file\n";
            return false;
        } else {
            std::cerr << "Unknown arg: " << arg << "\n";
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) return 1;

    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    std::vector<spdlog::sink_ptr> sinks{console_sink};
    if (!opt.log_file.empty()) {
        sinks.push_back(std::make_shared<spdlog::sinks::basic_file_sink_mt>(opt.log_file, true));
    }
    auto logger = std::make_shared<spdlog::logger>("build", sinks.begin(), sinks.end());
    spdlog::set_default_logger(logger);
    spdlog::set_pattern("[%H:%M:%S] [%^%l%$] %v");

    if (opt.pack == "antelopev2") {
        opt.det_model = "models/insightface-openvino/antelopev2/scrfd_10g_bnkps.xml";
        opt.rec_model = "models/insightface-openvino/antelopev2/glintr100.xml";
    } else if (opt.pack == "buffalo_l") {
        opt.det_model = "models/insightface-openvino/buffalo_l/det_10g.xml";
        opt.rec_model = "models/insightface-openvino/buffalo_l/w600k_r50.xml";
    }

    if (opt.feature_bin.empty()) {
        opt.feature_bin = opt.faces_dir + "/features_" + opt.pack + ".bin";
    }

    if (opt.threads == 0) {
        opt.threads = std::thread::hardware_concurrency();
        if (opt.threads == 0) opt.threads = 4;
    }

    if (opt.streams < 1) {
        opt.streams = static_cast<int>(opt.threads);
    }

    std::filesystem::create_directories(opt.faces_dir);
    std::filesystem::path bin_path(opt.feature_bin);
    if (!bin_path.parent_path().empty()) {
        std::filesystem::create_directories(bin_path.parent_path());
    }

    auto model_ctx = std::make_shared<ModelContext>(opt.det_model, opt.rec_model, "CPU",
                                                    opt.det_w, opt.det_h, opt.streams);
    Engine engine(model_ctx);
    Gallery gallery;
    if (!gallery.rebuild(opt.faces_dir, opt.feature_bin, engine, opt.threads)) {
        spdlog::error("Failed to rebuild gallery from {}", opt.faces_dir);
        return 1;
    }

    spdlog::info("Rebuild complete: {} entries -> {}", gallery.size(), opt.feature_bin);
    return 0;
}
