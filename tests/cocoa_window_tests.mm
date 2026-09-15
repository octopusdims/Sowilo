#include "app/cocoa_window.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>
#import <AppKit/AppKit.h>

namespace {
void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}
template<typename Predicate>
void until(sowilo::CocoaWindow &window, Predicate predicate) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!predicate() && std::chrono::steady_clock::now() < deadline) {
        (void)window.poll();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(predicate(), "native window state did not settle");
}
} // namespace

int main() {
    @autoreleasepool {
        try {
            {
                sowilo::CocoaWindow window{96, 64};
                check(window.poll(), "new window is closed");
                auto surface = window.surface();
                check(surface.kind == runes::SurfaceKind::cocoa_view && surface.handle,
                      "window did not expose a Cocoa view");
                NSView *view = (__bridge NSView *)surface.handle;
                window.resize(173, 91);
                (void)window.poll();
                const auto backing = [view convertRectToBacking:view.bounds];
                const auto [width, height] = window.framebuffer_size();
                check(view.bounds.size.width == 173 && view.bounds.size.height == 91,
                      "resize did not set the content size in points");
                check(width == backing.size.width && height == backing.size.height,
                      "drawable size ignored the backing scale");
                [view.window miniaturize:nil];
                until(window, [&] { return view.window.miniaturized; });
                check(window.open() && window.framebuffer_size().first == 0,
                      "minimized window was closed or remained drawable");
                [view.window deminiaturize:nil];
                until(window, [&] { return !view.window.miniaturized; });
                check(window.framebuffer_size().first == width, "restore lost drawable size");
                [view.window performClose:nil];
                check(!window.poll(), "native close did not stop the preview");
            }
            {
                sowilo::CocoaWindow window{96, 64};
                check(window.poll(), "reopening a preview failed");
                NSView *view = (__bridge NSView *)window.surface().handle;
                NSEvent *escape = [NSEvent keyEventWithType:NSEventTypeKeyDown location:NSZeroPoint
                                              modifierFlags:0 timestamp:0 windowNumber:view.window.windowNumber
                                                    context:nil characters:@"\x1b" charactersIgnoringModifiers:@"\x1b"
                                                  isARepeat:NO keyCode:53];
                [NSApp postEvent:escape atStart:YES];
                check(!window.poll(), "Escape did not close the preview through the event loop");
            }
            {
                sowilo::CocoaWindow window{96, 64};
                check(window.poll(), "reopening before Quit failed");
                [NSApp terminate:nil];
                check(!window.poll(), "Quit did not close the preview and return control to the CLI");
            }
            std::cout << "Cocoa backing pixels, minimize/restore, close, Escape and Quit passed\n";
            return 0;
        } catch (const std::exception &error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
}
