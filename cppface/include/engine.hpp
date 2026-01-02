// engine.hpp
// Encapsulates OpenVINO detector/recognizer pipelines for SCRFD + ArcFace.
#pragma once

#include <array>
#include <opencv2/opencv.hpp>
#include <openvino/openvino.hpp>
#include <string>
#include <vector>

struct FaceDetection {
    cv::Rect2f bbox;
    std::array<cv::Point2f, 5> kps;
    float score;
};

class Engine {
public:
    Engine(const std::string& det_model_path,
           const std::string& rec_model_path,
           const std::string& device = "CPU",
           int det_width = 640,
           int det_height = 640);

    std::vector<FaceDetection> detect(const cv::Mat& frame,
                                      float score_thresh = 0.5f,
                                      float nms_thresh = 0.45f);

    bool extract(const cv::Mat& aligned_face,
                 std::array<float, 512>& feature);

    int embedding_dim() const { return 512; }

private:
    void build_detector(const std::string& model_path);
    void build_recognizer(const std::string& model_path);

    std::vector<FaceDetection> decode_detections(const std::array<ov::Tensor, 3>& scores,
                                                 const std::array<ov::Tensor, 3>& bboxes,
                                                 const std::array<ov::Tensor, 3>& kps,
                                                 float score_thresh,
                                                 float nms_thresh,
                                                 float scale_x,
                                                 float scale_y) const;

    ov::Core core_;
    ov::CompiledModel det_model_;
    ov::CompiledModel rec_model_;
    ov::InferRequest det_request_;
    ov::InferRequest rec_request_;
    std::string device_;
    int det_width_;
    int det_height_;
};
