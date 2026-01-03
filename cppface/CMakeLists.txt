cmake_minimum_required(VERSION 3.16)
project(monitor LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_TYPE Release)

find_package(OpenVINO REQUIRED COMPONENTS Runtime)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio calib3d)
find_package(spdlog REQUIRED)
find_package(SQLite3 REQUIRED)
find_package(FAISS REQUIRED)
find_package(JPEG REQUIRED)

add_executable(monitor
    src/main.cpp
    src/engine.cpp
    src/gallery.cpp
    src/utils.cpp
    src/db.cpp
)

target_include_directories(monitor PRIVATE include)
target_link_libraries(monitor PRIVATE openvino::runtime ${OpenCV_LIBS} spdlog::spdlog SQLite::SQLite3 JPEG::JPEG)
if(TARGET FAISS::faiss)
    target_link_libraries(monitor PRIVATE FAISS::faiss)
elseif(TARGET faiss)
    target_link_libraries(monitor PRIVATE faiss)
else()
    target_include_directories(monitor PRIVATE ${FAISS_INCLUDE_DIRS})
    target_link_libraries(monitor PRIVATE ${FAISS_LIBRARIES})
endif()

target_compile_definitions(monitor PRIVATE SPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_INFO)

add_executable(build_features
    src/build_features.cpp
    src/engine.cpp
    src/gallery.cpp
    src/utils.cpp
)

target_include_directories(build_features PRIVATE include)
target_link_libraries(build_features PRIVATE openvino::runtime ${OpenCV_LIBS} spdlog::spdlog JPEG::JPEG)
if(TARGET FAISS::faiss)
    target_link_libraries(build_features PRIVATE FAISS::faiss)
elseif(TARGET faiss)
    target_link_libraries(build_features PRIVATE faiss)
else()
    target_include_directories(build_features PRIVATE ${FAISS_INCLUDE_DIRS})
    target_link_libraries(build_features PRIVATE ${FAISS_LIBRARIES})
endif()

target_compile_definitions(build_features PRIVATE SPDLOG_ACTIVE_LEVEL=SPDLOG_LEVEL_INFO)
