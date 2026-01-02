#include "utils.hpp"

#include <cmath>
#include <numeric>

cv::Mat align_face(const cv::Mat& frame,
                   const std::array<cv::Point2f, 5>& landmarks,
                   int output_size) {
    // Guard against tiny / invalid boxes
    float min_side = std::min({frame.cols, frame.rows});
    if (min_side < 20) return {};

    std::vector<cv::Point2f> src_pts(landmarks.begin(), landmarks.end());
    std::vector<cv::Point2f> dst_pts;
    dst_pts.reserve(5);
    float scale = output_size / 112.0f;
    for (const auto& p : kReferenceLandmarks) dst_pts.push_back(p * scale);

    cv::Mat affine = cv::estimateAffinePartial2D(src_pts, dst_pts, cv::noArray(), cv::LMEDS);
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
