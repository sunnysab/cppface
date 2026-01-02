#include "engine.hpp"
#include "utils.hpp"

#include <algorithm>
#include <optional>
#include <spdlog/spdlog.h>
#include <openvino/core/preprocess/pre_post_process.hpp>

namespace {
} // namespace

Engine::Engine(const std::string& det_model_path,
               const std::string& rec_model_path,
               const std::string& device,
               int det_width,
               int det_height)
    : device_(device),
      det_width_(det_width),
      det_height_(det_height) {
    build_detector(det_model_path);
    build_recognizer(rec_model_path);
}

void Engine::build_detector(const std::string& model_path) {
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
    det_model_ = core_.compile_model(
        processed, device_,
        {ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT)});
    det_request_ = det_model_.create_infer_request();
    spdlog::info("Detector loaded: {}", model_path);
}

void Engine::build_recognizer(const std::string& model_path) {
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
    rec_model_ = core_.compile_model(
        processed, device_,
        {ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT)});
    rec_request_ = rec_model_.create_infer_request();
    spdlog::info("Recognizer loaded: {}", model_path);
}

std::vector<FaceDetection> Engine::decode_detections(const std::array<ov::Tensor, 3>& scores,
                                                     const std::array<ov::Tensor, 3>& bboxes,
                                                     const std::array<ov::Tensor, 3>& kps,
                                                     float score_thresh,
                                                     float nms_thresh,
                                                     float scale_x,
                                                     float scale_y) const {
    // SCRFD decode (exactly mirroring InsightFace distance2bbox/kps)
    static const int strides[3] = {8, 16, 32};
    const int num_anchors = 2;
    std::vector<FaceDetection> proposals;

    for (int s = 0; s < 3; ++s) {
        const float* score_ptr = scores[s].data<const float>();
        const float* bbox_ptr = bboxes[s].data<const float>();
        const float* kps_ptr = kps[s].data<const float>();

        int feat_w = det_width_ / strides[s];
        int feat_h = det_height_ / strides[s];
        const int num_anchors = 2;
        size_t per_level = static_cast<size_t>(feat_w * feat_h);
        size_t total = scores[s].get_size(); // 2 anchors * h * w

        for (size_t idx = 0; idx < total; ++idx) {
            float sc = score_ptr[idx];
            if (sc < score_thresh) continue;

            size_t anchor_idx = idx % num_anchors; // 0 or 1
            size_t loc_idx = idx / num_anchors;
            int y = static_cast<int>(loc_idx / feat_w);
            int x = static_cast<int>(loc_idx - y * feat_w);

            // anchor centers = meshgrid * stride; duplicated when num_anchors>1 (already unfolded)
            float cx = static_cast<float>(x * strides[s]);
            float cy = static_cast<float>(y * strides[s]);

            // distance2bbox (pred already per-pixel, multiply stride)
            float l = bbox_ptr[idx * 4 + 0] * strides[s];
            float t = bbox_ptr[idx * 4 + 1] * strides[s];
            float r = bbox_ptr[idx * 4 + 2] * strides[s];
            float b = bbox_ptr[idx * 4 + 3] * strides[s];

            float x1 = cx - l;
            float y1 = cy - t;
            float x2 = cx + r;
            float y2 = cy + b;

            FaceDetection det{};
            det.bbox = cv::Rect2f(cv::Point2f(x1 * scale_x, y1 * scale_y),
                                  cv::Point2f(x2 * scale_x, y2 * scale_y));
            det.score = sc;

            // distance2kps
            for (int k = 0; k < 5; ++k) {
                float dx = kps_ptr[idx * 10 + k * 2 + 0] * strides[s];
                float dy = kps_ptr[idx * 10 + k * 2 + 1] * strides[s];
                det.kps[k] = cv::Point2f((cx + dx) * scale_x,
                                         (cy + dy) * scale_y);
            }
            proposals.push_back(det);
        }
    }

    // NMS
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
        if (keep) final_dets.push_back(det);
    }
    return final_dets;
}

std::vector<FaceDetection> Engine::detect(const cv::Mat& frame,
                                          float score_thresh,
                                          float nms_thresh) {
    if (frame.empty()) return {};
    // Letterbox resize keeping aspect ratio (align with InsightFace scrfd.py)
    float width = static_cast<float>(frame.cols);
    float height = static_cast<float>(frame.rows);
    float target_w = static_cast<float>(det_width_);
    float target_h = static_cast<float>(det_height_);

    float r = std::min(target_w / width, target_h / height);
    int new_w = static_cast<int>(width * r);
    int new_h = static_cast<int>(height * r);

    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(new_w, new_h));
    cv::Mat det_img(det_height_, det_width_, CV_8UC3, cv::Scalar(0, 0, 0));
    resized.copyTo(det_img(cv::Rect(0, 0, new_w, new_h)));

    ov::Tensor input_tensor(ov::element::u8, {1, static_cast<size_t>(det_height_), static_cast<size_t>(det_width_), 3},
                            det_img.data);
    det_request_.set_input_tensor(input_tensor);
    det_request_.infer();

    std::array<ov::Tensor, 3> score_tensors;
    std::array<ov::Tensor, 3> bbox_tensors;
    std::array<ov::Tensor, 3> kps_tensors;

    auto outputs = det_model_.outputs(); // expected 9
    if (outputs.size() < 9) {
        spdlog::error("Unexpected detector outputs size {}", outputs.size());
        return {};
    }
    auto assign_by_name = [&](const std::string& name, const ov::Tensor& t) {
        if (name == "447") score_tensors[0] = t;
        else if (name == "451") bbox_tensors[0] = t;
        else if (name == "454") kps_tensors[0] = t;
        else if (name == "470") score_tensors[1] = t;
        else if (name == "474") bbox_tensors[1] = t;
        else if (name == "477") kps_tensors[1] = t;
        else if (name == "493") score_tensors[2] = t;
        else if (name == "497") bbox_tensors[2] = t;
        else if (name == "500") kps_tensors[2] = t;
    };

    for (size_t i = 0; i < outputs.size(); ++i) {
        auto t = det_request_.get_output_tensor(i);
        auto name = outputs[i].get_any_name();
        assign_by_name(name, t);
    }

    static bool logged = false;
    if (!logged) {
        std::stringstream ss;
        ss << "Detector outputs order: ";
        for (auto& o : outputs) ss << o.get_any_name() << " ";
        spdlog::info(ss.str());
        logged = true;
    }

    float final_scale = 1.0f / r; // same scale for x/y
    float scale_x = final_scale;
    float scale_y = final_scale;

    return decode_detections(score_tensors, bbox_tensors, kps_tensors,
                             score_thresh, nms_thresh, scale_x, scale_y);
}

bool Engine::extract(const cv::Mat& aligned_face, std::array<float, 512>& feature) {
    if (aligned_face.empty()) return false;
    cv::Mat input;
    if (aligned_face.size() != cv::Size(112, 112)) {
        cv::resize(aligned_face, input, cv::Size(112, 112));
    } else {
        input = aligned_face;
    }
    ov::Tensor input_tensor(ov::element::u8, {1, 112, 112, 3}, input.data);
    rec_request_.set_input_tensor(input_tensor);
    rec_request_.infer();
    auto out = rec_request_.get_output_tensor(0);
    const float* data = out.data<const float>();
    std::copy(data, data + 512, feature.begin());
    l2_normalize(feature);
    return true;
}
