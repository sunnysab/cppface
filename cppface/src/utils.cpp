#include "utils.hpp"

#include <cmath>
#include <numeric>

cv::Mat align_face(const cv::Mat& frame,
                   const std::array<cv::Point2f, 5>& landmarks,
                   int output_size) {
    // Guard against tiny / invalid boxes
    float min_side = std::min({frame.cols, frame.rows});
    if (min_side < 20) return {};

    const float scale = output_size / 112.0f;
    std::array<cv::Point2f, 3> src_tri = {
        landmarks[0], // left eye
        landmarks[1], // right eye
        (landmarks[3] + landmarks[4]) * 0.5f // mouth center
    };
    std::array<cv::Point2f, 3> dst_tri = {
        kReferenceLandmarks[0] * scale,
        kReferenceLandmarks[1] * scale,
        (kReferenceLandmarks[3] + kReferenceLandmarks[4]) * (0.5f * scale)
    };

    cv::Mat affine = cv::getAffineTransform(src_tri.data(), dst_tri.data());
    if (affine.empty()) return {};
    cv::Mat aligned;
    cv::warpAffine(frame, aligned, affine, cv::Size(output_size, output_size), cv::INTER_LINEAR);
    return aligned;
}

void l2_normalize(std::array<float, 512>& feat) {
    float sum = 0.0f;
    for (float v : feat) sum += v * v;
    float norm = std::sqrt(std::max(sum, 1e-12f));
    float inv = norm > 0.0f ? 1.0f / norm : 0.0f;
    for (float& v : feat) v *= inv;
}

float cosine_similarity(const std::array<float, 512>& a,
                        const std::array<float, 512>& b) {
    float dot = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) dot += a[i] * b[i];
    return dot;
}
