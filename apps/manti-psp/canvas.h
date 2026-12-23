/* Portable drawing for the PSP interface: rectangles, text and icons.
 * No PSP headers, so host tests render the same pixels as the device. */
#ifndef MANTI_PSP_CANVAS_H
#define MANTI_PSP_CANVAS_H

#include <stddef.h>
#include <stdint.h>

enum { CANVAS_WIDTH = 480, CANVAS_HEIGHT = 272 };

/* Rows are packed without padding. Each pixel is 0xAABBGGRR, which is the
 * byte order of the PSP 8888 display format on a little-endian CPU. */
typedef struct {
    uint32_t *pixels;
} MantiCanvas;

#define MANTI_RGB(r, g, b) \
    (0xFF000000u | (uint32_t)(b) << 16 | (uint32_t)(g) << 8 | (uint32_t)(r))

/* Coverage bitmaps baked by tools/psp_font.py. */
typedef struct {
    uint16_t offset;
    uint8_t width, height;
    int8_t left, top;
    uint8_t advance;
} Glyph;

typedef struct {
    const unsigned char *data;
    const Glyph *glyphs;
    int count, line_height;
} MantiFont;

/* Title holds only the letters of the name. Small also holds the icons. */
extern const MantiFont manti_font_title, manti_font_body, manti_font_small;

typedef enum { ICON_CROSS, ICON_CIRCLE, ICON_TRIANGLE, ICON_DPAD } MantiIcon;

/* One wrapped line as a byte range of the original text. */
typedef struct {
    size_t start, length;
} MantiLine;

/* Every call clips to the canvas. Corner radius is in pixels. */
void manti_fill(MantiCanvas *canvas, int x, int y, int width, int height, uint32_t color);
void manti_fill_round(MantiCanvas *canvas, int x, int y, int width, int height,
                      int radius, uint32_t color);

/* Draw bytes from the top of the line and return the x after the last glyph.
 * Text is ASCII plus dotless i in UTF-8. Anything else shows as '?'. */
int manti_text(MantiCanvas *canvas, const MantiFont *font, int x, int y,
               const char *text, size_t bytes, uint32_t color);
int manti_text_width(const MantiFont *font, const char *text, size_t bytes);

/* Icons exist in the small font only. Return the x after the icon. */
int manti_icon(MantiCanvas *canvas, int x, int y, MantiIcon icon, uint32_t color);

/* Break at spaces and newlines. Split a word only if it cannot fit alone.
 * Return the number of lines written, at most capacity. */
size_t manti_wrap(const MantiFont *font, const char *text, size_t bytes, int width,
                  MantiLine *lines, size_t capacity);

#endif
