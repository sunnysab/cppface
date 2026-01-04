// utils.hpp
#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

// Standard InsightFace reference landmarks for 112x112 align.
static const std::array<cv::Point2f, 5> kReferenceLandmarks = {
    cv::Point2f{38.2946f, 51.6963f},
    cv::Point2f{73.5318f, 51.6963f},
    cv::Point2f{56.0252f, 71.7366f},
    cv::Point2f{41.5493f, 92.3655f},
    cv::Point2f{70.7299f, 92.3655f},
};

cv::Mat align_face(const cv::Mat& frame,
                   const std::array<cv::Point2f, 5>& landmarks,
                   int output_size = 112);
cv::Mat align_face_weighted(const cv::Mat& frame,
                            const std::array<cv::Point2f, 5>& landmarks,
                            const std::array<float, 5>& weights,
                            int output_size = 112);

void l2_normalize(std::array<float, 512>& feat);
float cosine_similarity(const std::array<float, 512>& a,
                        const std::array<float, 512>& b);

cv::Mat apply_gamma(const cv::Mat& bgr, float gamma);
cv::Mat apply_clahe_l(const cv::Mat& bgr, double clip_limit, const cv::Size& grid);
cv::Mat enhance_face_roi(const cv::Mat& bgr,
                         float gamma,
                         float gamma_thresh,
                         bool use_clahe,
                         double clahe_clip,
                         const cv::Size& clahe_grid);

float calculate_pose_score(const std::array<cv::Point2f, 5>& kps);
float estimate_pitch_deg(const std::array<cv::Point2f, 5>& kps);
std::array<float, 5> landmark_weights_for_pitch(float pitch_deg);
bool is_face_on_border(const cv::Rect2f& box,
                        int img_w,
                        int img_h,
                        float margin_ratio = 0.02f);

// Simple bounded queue with drop-oldest policy for backpressure.
template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(size_t capacity) : capacity_(capacity) {}

    bool push_drop(T item, std::atomic<uint64_t>* drop_counter = nullptr) {
        std::unique_lock<std::mutex> lock(mtx_);
        if (capacity_ == 0) return false;
        if (queue_.size() >= capacity_) {
            queue_.pop_front();
            if (drop_counter) drop_counter->fetch_add(1, std::memory_order_relaxed);
        }
        queue_.push_back(std::move(item));
        cv_.notify_one();
        return true;
    }

    std::optional<T> pop(std::atomic<bool>& stop_flag) {
        std::unique_lock<std::mutex> lock(mtx_);
        cv_.wait(lock, [&] { return stop_flag.load() || !queue_.empty(); });
        if (queue_.empty()) return std::nullopt;
        T item = std::move(queue_.front());
        queue_.pop_front();
        return item;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mtx_);
        queue_.clear();
    }

    void notify() {
        cv_.notify_all();
    }

    size_t size() {
        std::lock_guard<std::mutex> lock(mtx_);
        return queue_.size();
    }

private:
    std::deque<T> queue_;
    size_t capacity_;
    std::mutex mtx_;
    std::condition_variable cv_;
};
