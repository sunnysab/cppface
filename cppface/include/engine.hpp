// engine.hpp
// Encapsulates OpenVINO detector/recognizer pipelines for SCRFD + ArcFace.
#pragma once

#include <array>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <memory>
#include <limits>
#include <string>
#include <vector>

struct FaceDetection {
    cv::Rect2f bbox;
    std::array<cv::Point2f, 5> kps;
    float score;
};

struct ModelContext {
    struct DetectorPorts {
        std::array<size_t, 3> score = {std::numeric_limits<size_t>::max(),
                                       std::numeric_limits<size_t>::max(),
                                       std::numeric_limits<size_t>::max()};
        std::array<size_t, 3> bbox = {std::numeric_limits<size_t>::max(),
                                      std::numeric_limits<size_t>::max(),
                                      std::numeric_limits<size_t>::max()};
        std::array<size_t, 3> kps = {std::numeric_limits<size_t>::max(),
                                     std::numeric_limits<size_t>::max(),
                                     std::numeric_limits<size_t>::max()};
    };

    ModelContext(const std::string& det_model_path,
                 const std::string& rec_model_path,
                 const std::string& device,
                 int det_width,
                 int det_height,
                 int num_streams = 1);

    ov::CompiledModel& det_model() { return det_model_; }
    ov::CompiledModel& rec_model() { return rec_model_; }
    const DetectorPorts& det_ports() const { return det_ports_; }
    int det_width() const { return det_width_; }
    int det_height() const { return det_height_; }
    int num_streams() const { return num_streams_; }

private:
    void build_detector(const std::string& model_path, const std::string& device);
    void build_recognizer(const std::string& model_path, const std::string& device);
    DetectorPorts det_ports_;
    ov::Core core_;
    ov::CompiledModel det_model_;
    ov::CompiledModel rec_model_;
    int det_width_;
    int det_height_;
    int num_streams_;
};

class Engine {
public:
    explicit Engine(std::shared_ptr<ModelContext> ctx);

    std::vector<FaceDetection> detect(const cv::Mat& frame,
                                      float score_thresh = 0.5f,
                                      float nms_thresh = 0.45f);

    bool extract(const cv::Mat& aligned_face,
                 std::array<float, 512>& feature);

    int embedding_dim() const { return 512; }
    std::shared_ptr<ModelContext> context() const { return ctx_; }

private:
    std::vector<FaceDetection> decode_detections(const std::array<ov::Tensor, 3>& scores,
                                                 const std::array<ov::Tensor, 3>& bboxes,
                                                 const std::array<ov::Tensor, 3>& kps,
                                                 float score_thresh,
                                                 float nms_thresh,
                                                 float scale_x,
                                                 float scale_y) const;

    std::shared_ptr<ModelContext> ctx_;
    ov::InferRequest det_request_;
    ov::InferRequest rec_request_;
    cv::Mat det_img_;
};
