//! The only C++ in the app: hand decoded frames to Qt's video sinks. Qt uploads them to the GPU
//! and converts YUV to RGB (BT.709, video range) in its own renderer.
use cpp::cpp;
use qttypes::QVariant;
use std::os::raw::c_void;

cpp! {{
    #include <QtCore/QVariant>
    #include <QtCore/QPointer>
    #include <QtCore/QMetaObject>
    #include <QtMultimedia/QVideoSink>
    #include <QtMultimedia/QVideoFrame>
    #include <QtMultimedia/QVideoFrameFormat>
    #include <QtQuick/QQuickWindow>
    #include <QtGui/QImage>
    #include <QtGui/QMatrix4x4>
    #include <cstring>
}}

/// Screenshot a QML window (passed in as `win` from QML) to a PNG. Used by the self-test.
pub fn grab_window(win: &QVariant, path: &str) -> bool {
    let path = qttypes::QString::from(path);
    cpp!(unsafe [win as "const QVariant*", path as "QString"] -> bool as "bool" {
        auto w = qobject_cast<QQuickWindow*>(win->value<QObject*>());
        if (!w) return false;
        return w->grabWindow().save(path);
    })
}

/// A 4x4 matrix (row-major values) as a QVariant holding a QMatrix4x4, which QML binds straight
/// to a `matrix4x4` property (and from there to a shader's mat4 uniform).
pub fn matrix4x4(v: &[f32; 16]) -> QVariant {
    let p = v.as_ptr();
    cpp!(unsafe [p as "const float*"] -> QVariant as "QVariant" {
        return QVariant::fromValue(QMatrix4x4(p));   // QMatrix4x4(const float*) takes row-major values
    })
}

/// A QVideoSink owned by a QML VideoOutput. The QML item outlives the decode thread.
#[derive(Clone, Copy)]
pub struct Sink(*mut c_void);
unsafe impl Send for Sink {}

impl Sink {
    /// From `videoOutput.videoSink` passed in from QML.
    pub fn from_variant(v: &QVariant) -> Option<Sink> {
        let p = cpp!(unsafe [v as "const QVariant*"] -> *mut c_void as "void*" {
            return qobject_cast<QVideoSink*>(v->value<QObject*>());
        });
        (!p.is_null()).then_some(Sink(p))
    }

    /// Copy one YUV 4:2:0 frame (P010 for 10-bit, NV12 for 8-bit) into a QVideoFrame and post it to
    /// the sink on the GUI thread.
    pub fn push(&self, w: i32, h: i32, ten_bit: bool, y: &[u8], y_stride: i32, uv: &[u8], uv_stride: i32) {
        let sink = self.0;
        let (yp, uvp) = (y.as_ptr(), uv.as_ptr());
        cpp!(unsafe [sink as "QVideoSink*", w as "int", h as "int", ten_bit as "bool",
                     yp as "const uchar*", y_stride as "int", uvp as "const uchar*", uv_stride as "int"] {
            QVideoFrameFormat fmt(QSize(w, h), ten_bit ? QVideoFrameFormat::Format_P010 : QVideoFrameFormat::Format_NV12);
            fmt.setColorSpace(QVideoFrameFormat::ColorSpace_BT709);
            fmt.setColorTransfer(QVideoFrameFormat::ColorTransfer_BT709);
            fmt.setColorRange(QVideoFrameFormat::ColorRange_Video);
            QVideoFrame f(fmt);
            if (!f.map(QVideoFrame::WriteOnly)) return;
            const int row = w * (ten_bit ? 2 : 1);
            for (int i = 0; i < h; ++i)
                memcpy(f.bits(0) + i * f.bytesPerLine(0), yp + i * y_stride, row);
            for (int i = 0; i < h / 2; ++i)
                memcpy(f.bits(1) + i * f.bytesPerLine(1), uvp + i * uv_stride, row);
            f.unmap();
            QPointer<QVideoSink> s(sink);
            QMetaObject::invokeMethod(sink, [s, f]() { if (s) s->setVideoFrame(f); }, Qt::QueuedConnection);
        });
    }
}
