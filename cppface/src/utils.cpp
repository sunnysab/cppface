#include "utils.hpp"

#include <algorithm>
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

float calculate_pose_score(const std::array<cv::Point2f, 5>& kps) {
    const cv::Point2f& left_eye = kps[0];
    const cv::Point2f& right_eye = kps[1];
    const cv::Point2f& nose = kps[2];

    float eyes_center_x = (left_eye.x + right_eye.x) * 0.5f;
    float eyes_dist = std::abs(right_eye.x - left_eye.x);
    if (eyes_dist < 1e-3f) return 0.0f;

    float offset = std::abs(nose.x - eyes_center_x);
    float ratio = offset / (eyes_dist + 1e-6f);

    if (ratio > 0.6f) return 0.1f;
    float score = 1.0f - (ratio * 0.8f);
    return std::clamp(score, 0.0f, 1.0f);
}

bool is_face_on_border(const cv::Rect2f& box,
                        int img_w,
                        int img_h,
                        float margin_ratio) {
    float margin_w = img_w * margin_ratio;
    float margin_h = img_h * margin_ratio;
    if (box.x < margin_w || box.y < margin_h) return true;
    if (box.br().x > img_w - margin_w || box.br().y > img_h - margin_h) return true;
    return false;
}
