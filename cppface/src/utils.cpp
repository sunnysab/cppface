#include "utils.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace {
bool estimate_similarity_transform_weighted(const std::vector<cv::Point2f>& src,
                                            const std::vector<cv::Point2f>& dst,
                                            const std::array<float, 5>& weights,
                                            cv::Mat& out_affine) {
    if (src.size() != 5 || dst.size() != 5) return false;
    double sum_w = 0.0;
    cv::Point2d mean_src(0.0, 0.0), mean_dst(0.0, 0.0);
    for (size_t i = 0; i < 5; ++i) {
        double w = std::max(0.0f, weights[i]);
        sum_w += w;
        mean_src.x += w * src[i].x;
        mean_src.y += w * src[i].y;
        mean_dst.x += w * dst[i].x;
        mean_dst.y += w * dst[i].y;
    }
    if (sum_w <= 1e-6) return false;
    mean_src.x /= sum_w;
    mean_src.y /= sum_w;
    mean_dst.x /= sum_w;
    mean_dst.y /= sum_w;

    cv::Matx22d cov(0.0, 0.0, 0.0, 0.0);
    double var_src = 0.0;
    for (size_t i = 0; i < 5; ++i) {
        double w = std::max(0.0f, weights[i]) / sum_w;
        cv::Point2d xs(src[i].x - mean_src.x, src[i].y - mean_src.y);
        cv::Point2d ys(dst[i].x - mean_dst.x, dst[i].y - mean_dst.y);
        cov(0, 0) += w * ys.x * xs.x;
        cov(0, 1) += w * ys.x * xs.y;
        cov(1, 0) += w * ys.y * xs.x;
        cov(1, 1) += w * ys.y * xs.y;
        var_src += w * (xs.x * xs.x + xs.y * xs.y);
    }
    if (var_src <= 1e-9) return false;

    cv::Mat cov_mat(2, 2, CV_64F);
    cov_mat.at<double>(0, 0) = cov(0, 0);
    cov_mat.at<double>(0, 1) = cov(0, 1);
    cov_mat.at<double>(1, 0) = cov(1, 0);
    cov_mat.at<double>(1, 1) = cov(1, 1);
    cv::SVD svd(cov_mat);
    cv::Mat U = svd.u;
    cv::Mat Vt = svd.vt;
    cv::Mat R = U * Vt;
    double det = cv::determinant(R);
    if (det < 0) {
        cv::Mat diag = cv::Mat::eye(2, 2, CV_64F);
        diag.at<double>(1, 1) = -1.0;
        R = U * diag * Vt;
    }
    double trace = svd.w.at<double>(0) + svd.w.at<double>(1) * (det < 0 ? -1.0 : 1.0);
    double scale = trace / var_src;
    cv::Mat t = (cv::Mat_<double>(2, 1) << mean_dst.x, mean_dst.y) -
                scale * R * (cv::Mat_<double>(2, 1) << mean_src.x, mean_src.y);

    out_affine = (cv::Mat_<double>(2, 3) <<
        scale * R.at<double>(0, 0), scale * R.at<double>(0, 1), t.at<double>(0),
        scale * R.at<double>(1, 0), scale * R.at<double>(1, 1), t.at<double>(1));
    return true;
}
} // namespace

cv::Mat apply_gamma(const cv::Mat& bgr, float gamma) {
    if (bgr.empty()) return {};
    float inv = 1.0f / std::max(gamma, 1e-3f);
    cv::Mat lut(1, 256, CV_8U);
    for (int i = 0; i < 256; ++i) {
        float v = std::pow(i / 255.0f, inv) * 255.0f;
        lut.at<uchar>(i) = static_cast<uchar>(std::clamp(v, 0.0f, 255.0f));
    }
    cv::Mat out;
    cv::LUT(bgr, lut, out);
    return out;
}

cv::Mat apply_clahe_l(const cv::Mat& bgr, double clip_limit, const cv::Size& grid) {
    if (bgr.empty()) return {};
    cv::Mat lab;
    cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);
    std::vector<cv::Mat> channels;
    cv::split(lab, channels);
    auto clahe = cv::createCLAHE(clip_limit, grid);
    clahe->apply(channels[0], channels[0]);
    cv::merge(channels, lab);
    cv::Mat out;
    cv::cvtColor(lab, out, cv::COLOR_Lab2BGR);
    return out;
}

cv::Mat enhance_face_roi(const cv::Mat& bgr,
                         float gamma,
                         float gamma_thresh,
                         bool use_clahe,
                         double clahe_clip,
                         const cv::Size& clahe_grid) {
    if (bgr.empty()) return {};
    cv::Mat out = bgr;
    if (gamma > 0.0f) {
        cv::Mat gray;
        cv::cvtColor(out, gray, cv::COLOR_BGR2GRAY);
        double mean_luma = cv::mean(gray)[0];
        if (mean_luma < gamma_thresh) {
            out = apply_gamma(out, gamma);
        }
    }
    if (use_clahe) {
        out = apply_clahe_l(out, clahe_clip, clahe_grid);
    }
    return out;
}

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

cv::Mat align_face_weighted(const cv::Mat& frame,
                            const std::array<cv::Point2f, 5>& landmarks,
                            const std::array<float, 5>& weights,
                            int output_size) {
    float min_side = std::min({frame.cols, frame.rows});
    if (min_side < 20) return {};

    std::vector<cv::Point2f> src_pts(landmarks.begin(), landmarks.end());
    std::vector<cv::Point2f> dst_pts;
    dst_pts.reserve(5);
    float scale = output_size / 112.0f;
    for (const auto& p : kReferenceLandmarks) dst_pts.push_back(p * scale);

    cv::Mat affine;
    if (!estimate_similarity_transform_weighted(src_pts, dst_pts, weights, affine)) {
        affine = cv::estimateAffinePartial2D(src_pts, dst_pts, cv::noArray(), cv::LMEDS);
    }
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

float estimate_pitch_deg(const std::array<cv::Point2f, 5>& kps) {
    const cv::Point2f& left_eye = kps[0];
    const cv::Point2f& right_eye = kps[1];
    const cv::Point2f& nose = kps[2];
    const cv::Point2f& left_mouth = kps[3];
    const cv::Point2f& right_mouth = kps[4];
    float eye_y = (left_eye.y + right_eye.y) * 0.5f;
    float mouth_y = (left_mouth.y + right_mouth.y) * 0.5f;
    float denom = mouth_y - eye_y;
    if (std::abs(denom) < 1e-3f) return 90.0f;
    float ratio = (nose.y - eye_y) / denom;
    float pitch = std::abs((0.5f - ratio) * 90.0f);
    return std::clamp(pitch, 0.0f, 90.0f);
}

std::array<float, 5> landmark_weights_for_pitch(float pitch_deg) {
    float eye_w = 1.0f;
    if (pitch_deg > 20.0f) eye_w = 0.6f;
    if (pitch_deg > 35.0f) eye_w = 0.35f;
    return {eye_w, eye_w, 1.25f, 1.0f, 1.0f};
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
