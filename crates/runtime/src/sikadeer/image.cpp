// The OCR feature uses the same native OpenCV color, EXIF and resize rules as the reference.
// All output arrays except decoded pixels are allocated and owned by the Rust caller.
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <cstring>
#include <memory>

extern "C" unsigned char* of_ocr_decode(const unsigned char* data, int len, int* dims) noexcept {
    try {
        cv::Mat src(1, len, CV_8U, const_cast<unsigned char*>(data));
        auto bgr = cv::imdecode(src, cv::IMREAD_COLOR);
        if (bgr.empty() || bgr.total() > 24000000 || bgr.type() != CV_8UC3) return nullptr;
        auto bytes = std::make_unique<unsigned char[]>(bgr.total()*3);
        cv::Mat rgb(bgr.rows, bgr.cols, CV_8UC3, bytes.get());
        cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
        dims[0] = rgb.rows;
        dims[1] = rgb.cols;
        return bytes.release();
    } catch (...) { return nullptr; }
}

extern "C" void of_ocr_drop(unsigned char* ptr) noexcept { delete[] ptr; }

extern "C" int of_ocr_resize(const unsigned char* data, int h, int w, unsigned char* out,
                              int oh, int ow, bool smaller) noexcept {
    try {
        cv::Mat src(h, w, CV_8UC3, const_cast<unsigned char*>(data));
        cv::Mat dst(oh, ow, CV_8UC3, out);
        cv::resize(src, dst, dst.size(), 0, 0, smaller ? cv::INTER_AREA : cv::INTER_CUBIC);
        return dst.data == out;
    } catch (...) { return 0; }
}

// Binary morphology used by the upstream page reader. Geometry, document
// order, text recognition and field checks are handled in Rust.
#include <algorithm>
#include <vector>
static cv::Mat opened(const cv::Mat& ink, int h, int w) {
    cv::Mat dst;
    cv::morphologyEx(ink, dst, cv::MORPH_OPEN, cv::Mat::ones(h,w,CV_8U));
    return dst;
}

static cv::Mat darkness(const cv::Mat& g) {
    cv::Mat bg;
    cv::morphologyEx(g, bg, cv::MORPH_CLOSE, cv::Mat::ones(25,25,CV_8U));
    return (bg-g)>28;
}

extern "C" int of_ocr_blocks(unsigned char* data, int h, int w, int* out, int cap, double* height) noexcept {
    try {
        cv::Mat src(h,w,CV_8UC3,data),gray,mask,ink,labels,stats,centers;
        cv::cvtColor(src,gray,cv::COLOR_RGB2GRAY);
        ink = gray<160;
        cv::dilate(opened(ink,1,std::max(40,int(w*0.08))) | opened(ink,std::max(40,int(h*0.08)),1),
                   mask, cv::Mat::ones(3,3,CV_8U));
        src.setTo(cv::Scalar::all(255),mask);
        gray.setTo(255,mask);
        ink = darkness(gray);
        int n = cv::connectedComponentsWithStats(ink,labels,stats,centers,8);
        std::vector<int> heights;
        for(int i=1;i<n;++i) {
            int v=stats.at<int>(i,3);
            if(v>3 && v<h*0.1) heights.push_back(v);
        }
        std::sort(heights.begin(),heights.end());
        auto m=heights.size();
        double ch=m ? 0.5*(heights[m/2]+heights[(m-1)/2]) : h/60.0;
        *height=ch;
        cv::dilate(ink,mask,cv::Mat::ones(std::max(3,int(0.9*ch)),std::max(5,int(2*ch)),CV_8U));
        n=cv::connectedComponentsWithStats(mask,labels,stats,centers,8);
        int found=0;
        for(int i=1;i<n;++i) {
            auto s=stats.ptr<int>(i);
            if(s[2]<=w*0.01 || s[3]<=h*0.004 || s[4]<=0) continue;
            if(found>=cap) return -1;
            out[4*found]=s[0]; out[4*found+1]=s[1];
            out[4*found+2]=s[0]+s[2]; out[4*found+3]=s[1]+s[3];
            ++found;
        }
        return found;
    } catch (...) { return -1; }
}

extern "C" int of_ocr_ink(const unsigned char* data, int h, int w, unsigned char* out) noexcept {
    try {
        cv::Mat src(h,w,CV_8UC3,const_cast<unsigned char*>(data)),g,mask;
        cv::cvtColor(src,g,cv::COLOR_RGB2GRAY);
        cv::GaussianBlur(g,g,cv::Size(),1.0);
        cv::Mat ink=darkness(g);
        for (int i=0;i<2;++i) {
            cv::dilate(opened(ink,i ? std::max(40,h/3):1,i ? 1:std::max(40,w/3)),
                       mask,cv::Mat::ones(3,3,CV_8U));
            ink.setTo(0,mask);
        }
        for(int i=0;i<h;++i) std::memcpy(out+i*w,ink.ptr(i),w);
        return 1;
    } catch (...) { return 0; }
}
