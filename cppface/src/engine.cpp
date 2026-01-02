#include "engine.hpp"
#include "utils.hpp"

#include <algorithm>
#include <optional>
#include <spdlog/spdlog.h>
#include <openvino/core/preprocess/pre_post_process.hpp>

namespace {
std::optional<int> output_index_from_name(const std::string& name) {
    if (name == "448" || name == "447" || name == "451" || name == "454") return 0;
    if (name == "471" || name == "470" || name == "474" || name == "477") return 1;
    if (name == "494" || name == "493" || name == "497" || name == "500") return 2;
    return std::nullopt;
}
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
    std::vector<FaceDetection> proposals;
    for (int s = 0; s < 3; ++s) {
        const float* score_ptr = scores[s].data<const float>();
        const float* bbox_ptr = bboxes[s].data<const float>();
        const float* kps_ptr = kps[s].data<const float>();
        size_t num = scores[s].get_size();
        for (size_t i = 0; i < num; ++i) {
            float sc = score_ptr[i];
            if (sc < score_thresh) continue;
            FaceDetection det{};
            float x1 = bbox_ptr[i * 4 + 0] * scale_x;
            float y1 = bbox_ptr[i * 4 + 1] * scale_y;
            float x2 = bbox_ptr[i * 4 + 2] * scale_x;
            float y2 = bbox_ptr[i * 4 + 3] * scale_y;
            det.bbox = cv::Rect2f(cv::Point2f(x1, y1), cv::Point2f(x2, y2));
            det.score = sc;
            for (int k = 0; k < 5; ++k) {
                float lx = kps_ptr[i * 10 + k * 2 + 0] * scale_x;
                float ly = kps_ptr[i * 10 + k * 2 + 1] * scale_y;
                det.kps[k] = cv::Point2f(lx, ly);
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
    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(det_width_, det_height_));

    ov::Tensor input_tensor(ov::element::u8, {1, static_cast<size_t>(det_height_), static_cast<size_t>(det_width_), 3},
                            resized.data);
    det_request_.set_input_tensor(input_tensor);
    det_request_.infer();

    std::array<ov::Tensor, 3> score_tensors;
    std::array<ov::Tensor, 3> bbox_tensors;
    std::array<ov::Tensor, 3> kps_tensors;
    std::array<bool,3> score_filled{false,false,false};
    std::array<bool,3> bbox_filled{false,false,false};
    std::array<bool,3> kps_filled{false,false,false};

    auto outputs = det_model_.outputs();
    static bool logged = false;
    if (!logged) {
        std::stringstream ss;
        ss << "Detector outputs: ";
        for (auto& o : outputs) ss << o.get_any_name() << " ";
        spdlog::info(ss.str());
        logged = true;
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto name = outputs[i].get_any_name();
        auto idx = output_index_from_name(name);
        if (!idx) continue;
        if (name == "448" || name == "447" || name == "471" || name == "470" || name == "494" || name == "493") {
            score_tensors[*idx] = det_request_.get_output_tensor(i);
            score_filled[*idx] = true;
        } else if (name == "451" || name == "474" || name == "497") {
            bbox_tensors[*idx] = det_request_.get_output_tensor(i);
            bbox_filled[*idx] = true;
        } else if (name == "454" || name == "477" || name == "500") {
            kps_tensors[*idx] = det_request_.get_output_tensor(i);
            kps_filled[*idx] = true;
        }
    }

    for (int i = 0; i < 3; ++i) {
        if (!score_filled[i] || !bbox_filled[i] || !kps_filled[i]) {
            spdlog::error("Detector output missing for stride {}", i);
            return {};
        }
    }

    float scale_x = static_cast<float>(frame.cols) / static_cast<float>(det_width_);
    float scale_y = static_cast<float>(frame.rows) / static_cast<float>(det_height_);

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
