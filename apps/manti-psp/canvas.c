/* Software renderer for the PSP interface. It draws into ordinary memory so
 * blending never reads slow, uncached video memory. */
#include "canvas.h"
#include "font.inc"

enum { DOTLESS_I = 95, FIRST_ICON = 96 };

/* Clip first, so callers can place partly visible items without checks. */
void manti_fill(MantiCanvas *c, int x, int y, int width, int height, uint32_t color)
{
    int right = x + width, bottom = y + height;
    if (x < 0) x = 0;
    if (y < 0) y = 0;
    if (right > CANVAS_WIDTH) right = CANVAS_WIDTH;
    if (bottom > CANVAS_HEIGHT) bottom = CANVAS_HEIGHT;
    for (; y < bottom; ++y)
        for (int i = x; i < right; ++i)
            c->pixels[y * CANVAS_WIDTH + i] = color;
}

/* Mix one channel pair at a time. Coverage 255 must give the exact color. */
static uint32_t blend(uint32_t under, uint32_t over, unsigned coverage)
{
    unsigned a = coverage + (coverage >> 7);  // Map 0..255 to 0..256.
    uint32_t rb = ((under & 0xFF00FF) * (256 - a) + (over & 0xFF00FF) * a) >> 8;
    uint32_t g = ((under & 0x00FF00) * (256 - a) + (over & 0x00FF00) * a) >> 8;
    return 0xFF000000u | (rb & 0xFF00FF) | (g & 0x00FF00);
}

/* Smooth each corner with 4 x 4 samples per pixel. Integer arithmetic keeps
 * the host and device output identical. */
void manti_fill_round(MantiCanvas *c, int x, int y, int width, int height,
                      int radius, uint32_t color)
{
    manti_fill(c, x + radius, y, width - 2 * radius, height, color);
    manti_fill(c, x, y + radius, radius, height - 2 * radius, color);
    manti_fill(c, x + width - radius, y + radius, radius, height - 2 * radius, color);
    for (int j = 0; j < radius; ++j) {
        for (int i = 0; i < radius; ++i) {
            unsigned inside = 0;
            for (int s = 0; s < 16; ++s) {
                // Distances from the corner's center in eighths of a pixel.
                int dx = 8 * (radius - i) - 2 * (s % 4) - 1;
                int dy = 8 * (radius - j) - 2 * (s / 4) - 1;
                inside += dx * dx + dy * dy <= 64 * radius * radius;
            }
            const int px[] = {x + i, x + width - 1 - i};
            const int py[] = {y + j, y + height - 1 - j};
            for (int k = 0; k < 4; ++k) {
                int cx = px[k % 2], cy = py[k / 2];
                if (cx < 0 || cy < 0 || cx >= CANVAS_WIDTH || cy >= CANVAS_HEIGHT)
                    continue;
                uint32_t *pixel = &c->pixels[cy * CANVAS_WIDTH + cx];
                *pixel = blend(*pixel, color, inside * 255 / 16);
            }
        }
    }
}

/* Read one character and advance the position. Model output can contain any
 * byte. Replace a whole unsupported UTF-8 character with a single '?'. */
static int next_glyph(const char *text, size_t bytes, size_t *pos)
{
    unsigned char lead = (unsigned char)text[(*pos)++];
    if (lead >= 32 && lead < 127)
        return lead - 32;
    if (lead >= 0xC0) {
        int dotless = lead == 0xC4 && *pos < bytes && (unsigned char)text[*pos] == 0xB1;
        while (*pos < bytes && ((unsigned char)text[*pos] & 0xC0) == 0x80)
            ++*pos;
        if (dotless)
            return DOTLESS_I;
    }
    return '?' - 32;
}

/* Blend one coverage bitmap. Glyphs can overhang their advance box. */
static void draw_glyph(MantiCanvas *c, const MantiFont *font, int x, int y,
                       int index, uint32_t color)
{
    const Glyph *g = &font->glyphs[index];
    const unsigned char *source = font->data + g->offset;
    for (int j = 0; j < g->height; ++j) {
        for (int i = 0; i < g->width; ++i) {
            int px = x + g->left + i, py = y + g->top + j;
            unsigned coverage = source[j * g->width + i];
            if (coverage && px >= 0 && py >= 0 && px < CANVAS_WIDTH && py < CANVAS_HEIGHT) {
                uint32_t *pixel = &c->pixels[py * CANVAS_WIDTH + px];
                *pixel = blend(*pixel, color, coverage);
            }
        }
    }
}

int manti_text(MantiCanvas *c, const MantiFont *font, int x, int y,
               const char *text, size_t bytes, uint32_t color)
{
    for (size_t pos = 0; pos < bytes;) {
        int index = next_glyph(text, bytes, &pos);
        draw_glyph(c, font, x, y, index, color);
        x += font->glyphs[index].advance;
    }
    return x;
}

int manti_text_width(const MantiFont *font, const char *text, size_t bytes)
{
    int width = 0;
    for (size_t pos = 0; pos < bytes;)
        width += font->glyphs[next_glyph(text, bytes, &pos)].advance;
    return width;
}

int manti_icon(MantiCanvas *c, int x, int y, MantiIcon icon, uint32_t color)
{
    draw_glyph(c, &manti_font_small, x, y, FIRST_ICON + (int)icon, color);
    return x + manti_font_small.glyphs[FIRST_ICON + (int)icon].advance;
}

/* Each pass consumes at least one byte, so malformed text cannot loop. */
size_t manti_wrap(const MantiFont *font, const char *text, size_t bytes, int width,
                  MantiLine *lines, size_t capacity)
{
    size_t count = 0, pos = 0;
    while (pos < bytes && count < capacity) {
        size_t start = pos, end = bytes, next = bytes, space = 0;
        int used = 0, has_space = 0;
        for (size_t i = start; i < bytes;) {
            if (text[i] == '\n') {
                end = i;
                next = i + 1;
                break;
            }
            size_t after = i;
            used += font->glyphs[next_glyph(text, bytes, &after)].advance;
            if (used > width && i > start) {
                // Drop the space at the break. It would indent the next line.
                end = text[i] == ' ' ? i : has_space ? space : i;
                next = text[end] == ' ' ? end + 1 : end;
                break;
            }
            if (text[i] == ' ') {
                space = i;
                has_space = 1;
            }
            i = after;
        }
        lines[count++] = (MantiLine){start, end - start};
        pos = next;
    }
    return count;
}
