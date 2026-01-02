#include "engine.hpp"
#include "utils.hpp"

#include <algorithm>
#include <spdlog/spdlog.h>
#include <openvino/core/preprocess/pre_post_process.hpp>

ModelContext::ModelContext(const std::string& det_model_path,
                           const std::string& rec_model_path,
                           const std::string& device,
                           int det_width,
                           int det_height)
    : det_width_(det_width),
      det_height_(det_height) {
    build_detector(det_model_path, device);
    build_recognizer(rec_model_path, device);
}

void ModelContext::build_detector(const std::string& model_path, const std::string& device) {
    auto model = core_.read_model(model_path);
    ov::preprocess::PrePostProcessor ppp(model);
    ppp.input()
        .tensor()
        .set_element_type(ov::element::u8)
        .set_layout("NHWC")
        .set_color_format(ov::preprocess::ColorFormat::BGR);
    ppp.input()
        .preprocess()
        .convert_color(ov::preprocess::ColorFormat::RGB)
        .convert_element_type(ov::element::f32)
        .mean({127.5f, 127.5f, 127.5f})
        .scale({128.0f, 128.0f, 128.0f});
    ppp.input().model().set_layout("NCHW");
    auto processed = ppp.build();
    ov::AnyMap cfg;
    cfg[ov::hint::performance_mode.name()] = ov::hint::PerformanceMode::THROUGHPUT;
    cfg[ov::inference_num_threads.name()] = 1;
    cfg[ov::num_streams.name()] = 1;
    det_model_ = core_.compile_model(processed, device, cfg);

    auto outputs = det_model_.outputs();
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto& port = outputs[i];
        const auto& pshape = port.get_partial_shape();
        if (pshape.rank().is_dynamic() || pshape.rank().get_length() != 4) continue;
        if (pshape[1].is_dynamic() || pshape[2].is_dynamic() || pshape[3].is_dynamic()) continue;
        auto shape = pshape.to_shape(); // [N, C, H, W]
        int c = static_cast<int>(shape[1]);
        int w = static_cast<int>(shape[3]);
        if (w == 0) continue;
        int stride = det_width_ / w;
        int level = -1;
        if (stride == 8) level = 0;
        else if (stride == 16) level = 1;
        else if (stride == 32) level = 2;
        if (level < 0) continue;
        if (c == 2) det_ports_.score[level] = i;
        else if (c == 8) det_ports_.bbox[level] = i;
        else if (c == 20) det_ports_.kps[level] = i;
    }

    auto assign_by_name = [&](const std::string& name, size_t idx) {
        if (name == "447" || name == "score_8") det_ports_.score[0] = idx;
        else if (name == "470" || name == "score_16") det_ports_.score[1] = idx;
        else if (name == "493" || name == "score_32") det_ports_.score[2] = idx;
        else if (name == "451" || name == "bbox_8") det_ports_.bbox[0] = idx;
        else if (name == "474" || name == "bbox_16") det_ports_.bbox[1] = idx;
        else if (name == "497" || name == "bbox_32") det_ports_.bbox[2] = idx;
        else if (name == "454" || name == "kps_8") det_ports_.kps[0] = idx;
        else if (name == "477" || name == "kps_16") det_ports_.kps[1] = idx;
        else if (name == "500" || name == "kps_32") det_ports_.kps[2] = idx;
    };
    // If any port missing after shape-based mapping, fall back to name mapping.
    bool need_name_mapping = false;
    for (int i = 0; i < 3; ++i) {
        if (det_ports_.score[i] == std::numeric_limits<size_t>::max() ||
            det_ports_.bbox[i] == std::numeric_limits<size_t>::max() ||
            det_ports_.kps[i] == std::numeric_limits<size_t>::max()) {
            need_name_mapping = true;
            break;
        }
    }
    if (need_name_mapping) {
        for (size_t i = 0; i < outputs.size(); ++i) {
            assign_by_name(outputs[i].get_any_name(), i);
        }
    }

    for (int i = 0; i < 3; ++i) {
        if (det_ports_.score[i] == std::numeric_limits<size_t>::max() ||
            det_ports_.bbox[i] == std::numeric_limits<size_t>::max() ||
            det_ports_.kps[i] == std::numeric_limits<size_t>::max()) {
            spdlog::warn("Detector output mapping incomplete at stride level {}", i);
        }
    }
    spdlog::info("Detector loaded: {}", model_path);
}

void ModelContext::build_recognizer(const std::string& model_path, const std::string& device) {
    auto model = core_.read_model(model_path);
    ov::preprocess::PrePostProcessor ppp(model);
    ppp.input()
        .tensor()
        .set_element_type(ov::element::u8)
        .set_layout("NHWC")
        .set_color_format(ov::preprocess::ColorFormat::BGR);
    ppp.input()
        .preprocess()
        .convert_color(ov::preprocess::ColorFormat::RGB)
        .convert_element_type(ov::element::f32)
        .mean({127.5f, 127.5f, 127.5f})
        .scale({128.0f, 128.0f, 128.0f});
    ppp.input().model().set_layout("NCHW");
    auto processed = ppp.build();
    ov::AnyMap cfg;
    cfg[ov::hint::performance_mode.name()] = ov::hint::PerformanceMode::THROUGHPUT;
    cfg[ov::inference_num_threads.name()] = 1;
    cfg[ov::num_streams.name()] = 1;
    rec_model_ = core_.compile_model(processed, device, cfg);
    spdlog::info("Recognizer loaded: {}", model_path);
}

Engine::Engine(std::shared_ptr<ModelContext> ctx)
    : ctx_(std::move(ctx)) {
    det_request_ = ctx_->det_model().create_infer_request();
    rec_request_ = ctx_->rec_model().create_infer_request();
    det_img_.create(ctx_->det_height(), ctx_->det_width(), CV_8UC3);
}

std::vector<FaceDetection> Engine::decode_detections(const std::array<ov::Tensor, 3>& scores,
                                                     const std::array<ov::Tensor, 3>& bboxes,
                                                     const std::array<ov::Tensor, 3>& kps,
                                                     float score_thresh,
                                                     float nms_thresh,
                                                     float scale_x,
                                                     float scale_y) const {
    static const int strides[3] = {8, 16, 32};
    const int num_anchors = 2;
    std::vector<FaceDetection> proposals;
    proposals.reserve(2000);

    for (int s = 0; s < 3; ++s) {
        const float* score_ptr = scores[s].data<const float>();
        const float* bbox_ptr = bboxes[s].data<const float>();
        const float* kps_ptr = kps[s].data<const float>();

        int stride = strides[s];
        int feat_w = ctx_->det_width() / stride;
        int feat_h = ctx_->det_height() / stride;
        int spatial = feat_h * feat_w;
        size_t expected = static_cast<size_t>(num_anchors * spatial);
        if (scores[s].get_size() < expected) continue;

        for (int y = 0; y < feat_h; ++y) {
            int row_offset = y * feat_w;
            for (int x = 0; x < feat_w; ++x) {
                int base = row_offset + x;
                for (int a = 0; a < num_anchors; ++a) {
                    int idx = base * num_anchors + a; // data is spatial-major, anchor-minor
                    float sc = score_ptr[idx];
                    if (sc < score_thresh) continue;

                    float cx = static_cast<float>(x * stride);
                    float cy = static_cast<float>(y * stride);

                    float l = bbox_ptr[idx * 4 + 0] * stride;
                    float t = bbox_ptr[idx * 4 + 1] * stride;
                    float r = bbox_ptr[idx * 4 + 2] * stride;
                    float b = bbox_ptr[idx * 4 + 3] * stride;

                    float x1 = cx - l;
                    float y1 = cy - t;
                    float x2 = cx + r;
                    float y2 = cy + b;

                    FaceDetection det{};
                    det.bbox = cv::Rect2f(cv::Point2f(x1 * scale_x, y1 * scale_y),
                                          cv::Point2f(x2 * scale_x, y2 * scale_y));
                    det.score = sc;

                    for (int k = 0; k < 5; ++k) {
                        float dx = kps_ptr[idx * 10 + k * 2 + 0] * stride;
                        float dy = kps_ptr[idx * 10 + k * 2 + 1] * stride;
                        det.kps[k] = cv::Point2f((cx + dx) * scale_x,
                                                 (cy + dy) * scale_y);
                    }
                    proposals.push_back(det);
                }
            }
        }
    }

    std::sort(proposals.begin(), proposals.end(),
              [](const FaceDetection& a, const FaceDetection& b) { return a.score > b.score; });
    std::vector<FaceDetection> final_dets;
    for (const auto& det : proposals) {
        bool keep = true;
        for (const auto& kept : final_dets) {
            float xx1 = std::max(det.bbox.x, kept.bbox.x);
            float yy1 = std::max(det.bbox.y, kept.bbox.y);
            float xx2 = std::min(det.bbox.br().x, kept.bbox.br().x);
            float yy2 = std::min(det.bbox.br().y, kept.bbox.br().y);
            float w = std::max(0.0f, xx2 - xx1);
            float h = std::max(0.0f, yy2 - yy1);
            float inter = w * h;
            float union_area = det.bbox.area() + kept.bbox.area() - inter + 1e-5f;
            float iou = inter / union_area;
            if (iou > nms_thresh) {
                keep = false;
                break;
            }
        }
        if (!keep) continue;

        // Aspect ratio and min-size filtering to suppress flat/skinny false positives.
        float w = det.bbox.width;
        float h = det.bbox.height;
        if (w < 40.0f || h < 40.0f) continue;
        float ratio = h / (w + 1e-6f);
        if (ratio < 0.75f || ratio > 2.0f) continue;

        final_dets.push_back(det);
    }
    return final_dets;
}

std::vector<FaceDetection> Engine::detect(const cv::Mat& frame,
                                          float score_thresh,
                                          float nms_thresh) {
    if (frame.empty()) return {};
    float width = static_cast<float>(frame.cols);
    float height = static_cast<float>(frame.rows);
    float target_w = static_cast<float>(ctx_->det_width());
    float target_h = static_cast<float>(ctx_->det_height());

    float r = std::min(target_w / width, target_h / height);
    int new_w = static_cast<int>(width * r);
    int new_h = static_cast<int>(height * r);

    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(new_w, new_h));
    det_img_.setTo(cv::Scalar(0, 0, 0));
    resized.copyTo(det_img_(cv::Rect(0, 0, new_w, new_h)));

    ov::Tensor input_tensor(ov::element::u8, {1, static_cast<size_t>(ctx_->det_height()), static_cast<size_t>(ctx_->det_width()), 3},
                            det_img_.data);
    det_request_.set_input_tensor(input_tensor);
    det_request_.infer();

    std::array<ov::Tensor, 3> score_tensors;
    std::array<ov::Tensor, 3> bbox_tensors;
    std::array<ov::Tensor, 3> kps_tensors;
    const auto& ports = ctx_->det_ports();
    for (int i = 0; i < 3; ++i) {
        if (ports.score[i] == std::numeric_limits<size_t>::max() ||
            ports.bbox[i] == std::numeric_limits<size_t>::max() ||
            ports.kps[i] == std::numeric_limits<size_t>::max()) {
            static std::atomic<bool> once{false};
            if (!once.exchange(true)) {
                spdlog::error("Detector output indices are not initialized.");
            }
            return {};
        }
        score_tensors[i] = det_request_.get_output_tensor(ports.score[i]);
        bbox_tensors[i] = det_request_.get_output_tensor(ports.bbox[i]);
        kps_tensors[i] = det_request_.get_output_tensor(ports.kps[i]);
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        for (int i = 0; i < 3; ++i) {
            auto shape = score_tensors[i].get_shape();
            std::stringstream ss;
            ss << "SCRFD score[" << i << "] shape: ";
            for (size_t j = 0; j < shape.size(); ++j) {
                ss << shape[j] << (j + 1 == shape.size() ? "" : "x");
            }
            ss << " idx " << ports.score[i];
            spdlog::info(ss.str());
        }
    }

    float final_scale = 1.0f / r; // same scale for x/y
    auto dets = decode_detections(score_tensors, bbox_tensors, kps_tensors,
                                  score_thresh, nms_thresh, final_scale, final_scale);
    static std::atomic<int> dbg_frames{0};
    int f = dbg_frames.fetch_add(1);
    if (f < 5) {
        float max_score = 0.f;
        for (int s = 0; s < 3; ++s) {
            const float* p = score_tensors[s].data<const float>();
            size_t sz = score_tensors[s].get_size();
            for (size_t i = 0; i < sz; ++i) max_score = std::max(max_score, p[i]);
        }
        spdlog::info("Detect dbg frame {} -> {} faces, max score {:.3f}", f, dets.size(), max_score);
    }
    // Filter tiny/invalid boxes
    std::vector<FaceDetection> filtered;
    filtered.reserve(dets.size());
    for (auto& d : dets) {
        if (d.bbox.width <= 20 || d.bbox.height <= 20) continue;
        filtered.push_back(std::move(d));
    }
    return filtered;
}

bool Engine::extract(const cv::Mat& aligned_face, std::array<float, 512>& feature) {
    if (aligned_face.empty() || aligned_face.size() != cv::Size(112, 112)) return false;
    ov::Tensor input_tensor(ov::element::u8, {1, 112, 112, 3}, aligned_face.data);
    rec_request_.set_input_tensor(input_tensor);
    rec_request_.infer();
    auto out = rec_request_.get_output_tensor(0);
    const float* data = out.data<const float>();
    std::copy(data, data + 512, feature.begin());
    l2_normalize(feature);
    return true;
}
