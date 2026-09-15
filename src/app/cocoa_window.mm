#include "app/cocoa_window.hpp"
#include <stdexcept>
#import <AppKit/AppKit.h>

@interface SowiloPreviewView : NSView
@end
@implementation SowiloPreviewView
- (BOOL)acceptsFirstResponder { return YES; }
- (void)keyDown:(NSEvent *)event {
    if (event.keyCode == 53) [self.window performClose:nil];
    else [super keyDown:event];
}
@end

@interface SowiloWindowDelegate : NSObject <NSWindowDelegate>
@property(nonatomic) BOOL closed;
@end
@implementation SowiloWindowDelegate
- (void)windowWillClose:(NSNotification *)notification {
    (void)notification;
    self.closed = YES;
}
@end

@interface SowiloApplicationDelegate : NSObject <NSApplicationDelegate>
@end
@implementation SowiloApplicationDelegate
- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication *)application {
    // Cmd+Q and the Dock's Quit action follow the same completed-batch save
    // path as closing a window. AppKit must not exit before the CLI writes it.
    for (NSWindow *window in application.windows) {
        if ([window.contentView isKindOfClass:[SowiloPreviewView class]])
            [window performClose:nil];
    }
    return NSTerminateCancel;
}
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)application {
    (void)application;
    return NO;
}
@end

namespace sowilo {
namespace {
void require_main_thread() {
    if (![NSThread isMainThread]) throw std::logic_error("Cocoa preview requires the main thread");
}
void prepare_application() {
    // NSApplication's delegate is weak. Keep it alive for the CLI's lifetime,
    // including when tests create and destroy several preview windows.
    static SowiloApplicationDelegate *delegate;
    if (delegate) return;
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
    delegate = [[SowiloApplicationDelegate alloc] init];
    NSApp.delegate = delegate;
    auto menu = [[NSMenu alloc] init];
    auto item = [[NSMenuItem alloc] init];
    auto app_menu = [[NSMenu alloc] init];
    [app_menu addItemWithTitle:@"Quit Sowilo" action:@selector(terminate:) keyEquivalent:@"q"];
    item.submenu = app_menu;
    [menu addItem:item];
    NSApp.mainMenu = menu;
    [NSApp finishLaunching];
}
} // namespace

struct CocoaWindow::Impl {
    NSWindow *__strong window;
    SowiloWindowDelegate *__strong delegate;

    Impl(std::uint32_t width, std::uint32_t height) {
        @autoreleasepool {
            prepare_application();
            const NSRect frame = NSMakeRect(0, 0, width, height);
            window = [[NSWindow alloc] initWithContentRect:frame
                                                styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                                          NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
                                                  backing:NSBackingStoreBuffered defer:NO];
            if (!window) throw std::runtime_error("could not create a Cocoa preview window");
            window.releasedWhenClosed = NO;
            window.title = @"Sowilo";
            window.contentView = [[SowiloPreviewView alloc] initWithFrame:frame];
            delegate = [[SowiloWindowDelegate alloc] init];
            window.delegate = delegate;
            [window makeFirstResponder:window.contentView];
            [window center];
            [window makeKeyAndOrderFront:nil];
            [NSApp activateIgnoringOtherApps:YES];
        }
    }
    ~Impl() {
        @autoreleasepool {
            window.delegate = nil;
            [window close];
        }
    }
};

CocoaWindow::CocoaWindow(std::uint32_t width, std::uint32_t height) {
    require_main_thread();
    impl_ = std::make_unique<Impl>(width, height);
}
CocoaWindow::~CocoaWindow() = default;
runes::NativeSurface CocoaWindow::surface() const {
    return {runes::SurfaceKind::cocoa_view, (__bridge void *)impl_->window.contentView};
}
bool CocoaWindow::open() const { return !impl_->delegate.closed; }
bool CocoaWindow::poll() {
    require_main_thread();
    @autoreleasepool {
        while (NSEvent *event = [NSApp nextEventMatchingMask:NSEventMaskAny
                                                  untilDate:[NSDate distantPast]
                                                     inMode:NSDefaultRunLoopMode dequeue:YES]) {
            [NSApp sendEvent:event];
        }
        [NSApp updateWindows];
    }
    return open();
}
std::pair<std::uint32_t, std::uint32_t> CocoaWindow::framebuffer_size() const {
    require_main_thread();
    @autoreleasepool {
        if (!open() || impl_->window.miniaturized || !impl_->window.visible) return {0, 0};
        auto view = impl_->window.contentView;
        const auto backing = [view convertRectToBacking:view.bounds];
        if (backing.size.width < 1 || backing.size.height < 1) return {0, 0};
        return {static_cast<std::uint32_t>(backing.size.width),
                static_cast<std::uint32_t>(backing.size.height)};
    }
}
void CocoaWindow::close() {
    require_main_thread();
    @autoreleasepool { if (open()) [impl_->window performClose:nil]; }
}
void CocoaWindow::resize(std::uint32_t width, std::uint32_t height) {
    require_main_thread();
    @autoreleasepool { if (open()) [impl_->window setContentSize:NSMakeSize(width, height)]; }
}
} // namespace sowilo
