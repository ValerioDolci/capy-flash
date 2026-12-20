// Mistral 5 image processor and image tokens, CPU only:
//   - image_tokens: the 1540 cap with Python's half-to-even rounding, the ceil(/28) grid, the
//     --max-vision-tokens bound;
//   - resize_area against OpenCV 5.1's cv2.resize(..., INTER_AREA) on float RGB (both sides
//     shrinking: area averaging; otherwise OpenCV's linear form with area coefficients);
//   - with tekken.json in NINFER_TEST_MISTRAL5_TOKENIZER_DIR, encode_chat's image rows
//     ([IMG] x w, [IMG_BREAK], the last [IMG_END]), their spans, and _maybe_put_image_first.

#include "models/mistral5/frontend/chat_template.h"
#include "models/mistral5/frontend/processor.h"
#include "models/mistral5/frontend/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fe = ninfer::models::mistral5::frontend;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << "\n";
    }
}

void tokens_case(int w, int h, std::uint64_t max_tokens, std::uint32_t tw, std::uint32_t th) {
    const fe::ImageTokens t = fe::image_tokens(w, h, max_tokens);
    check(t.width == tw && t.height == th,
          "image_tokens " + std::to_string(w) + "x" + std::to_string(h) + " -> " +
              std::to_string(t.width) + "x" + std::to_string(t.height) + ", expected " +
              std::to_string(tw) + "x" + std::to_string(th));
}

void image_tokens() {
    tokens_case(100, 50, 3025, 4, 2);
    tokens_case(28, 28, 3025, 1, 1);
    tokens_case(29, 1, 3025, 2, 1);
    tokens_case(1540, 1540, 3025, 55, 55);
    // Above the cap both sides scale by 1540 / 3080 = 0.5: 1000 -> 500 -> 18 rows.
    tokens_case(3080, 1000, 3025, 55, 18);
    // 1009 * 0.5 = 504.5 rounds half to even to 504 (18 rows); half up would give 505 (19).
    tokens_case(3080, 1009, 3025, 55, 18);
    tokens_case(1011, 3080, 3025, 19, 55);
    // A smaller --max-vision-tokens scales the image further.
    const fe::ImageTokens small = fe::image_tokens(1540, 1540, 100);
    check(small.width > 0 && small.height > 0 &&
              static_cast<std::uint64_t>(small.width) * small.height <= 100,
          "image_tokens bound by max tokens");
}

void resize_case(const std::string& name, int w, int h, int ow, int oh,
                 const std::vector<float>& in, const std::vector<float>& expected) {
    std::vector<float> out(static_cast<std::size_t>(ow) * oh * 3, -1.0f);
    fe::resize_area(in.data(), w, h, out.data(), ow, oh);
    double worst = 0.0;
    for (std::size_t i = 0; i < out.size(); ++i) {
        worst = std::max(worst, static_cast<double>(std::fabs(out[i] - expected[i])));
    }
    check(worst <= 1e-3, "resize_area " + name + ": max |d| " + std::to_string(worst));
}

void resize_area() {
    // cv2.resize(a, (ow, oh), interpolation=cv2.INTER_AREA), a float32 HxWx3 of integers.
    resize_case("5x3 -> 2x2 (area)", 5, 3, 2, 2,
                {121, 131, 193, 243, 8,  36,  210, 242, 63,  79,  222, 108, 69,  211, 65,
                 104, 164, 140, 21,  7,  221, 192, 214, 137, 209, 84,  115, 201, 31,  77,
                 31,  116, 250, 34,  98, 103, 231, 52,  128, 67,  5,   192, 15,  71,  127},
                {154.53334045f, 106.40000153f, 126.73333740f, 134.93333435f, 177.33334351f,
                 89.26667786f, 77.60000610f, 101.06667328f, 168.46667480f, 120.13333130f,
                 56.80000305f, 136.86666870f});
    resize_case(
        "3x2 -> 5x4 (linear form)", 3, 2, 5, 4,
        {214, 66, 27, 76, 105, 208, 115, 23, 85, 153, 208, 186, 254, 48, 225, 14, 142, 70},
        {214.0f,        66.0f,  27.0f,  168.0f,       79.0f,        87.33333588f,  76.0f,
         105.0f,        208.0f, 102.0f, 50.33332825f, 126.0f,       115.0f,        23.0f,
         85.0f,         214.0f, 66.0f,  27.0f,        168.0f,       79.0f,         87.33333588f,
         76.0f,         105.0f, 208.0f, 102.0f,       50.33332825f, 126.0f,        115.0f,
         23.0f,         85.0f,  153.0f, 208.0f,       186.0f,       186.66665649f, 154.66665649f,
         199.0f,        254.0f, 48.0f,  225.0f,       94.0f,        110.66667175f, 121.66665649f,
         14.0f,         142.0f, 70.0f,  153.0f,       208.0f,       186.0f,        186.66665649f,
         154.66665649f, 199.0f, 254.0f, 48.0f,        225.0f,       94.0f,         110.66667175f,
         121.66665649f, 14.0f,  142.0f, 70.0f});
    resize_case(
        "4x3 -> 6x2 (wider, shorter: linear form)", 4, 3, 6, 2,
        {207, 21, 45,  60,  46,  205, 222, 149, 10,  24,  85, 110, 159, 122, 67,  40, 177, 188,
         8,   29, 115, 100, 227, 132, 107, 110, 170, 150, 44, 188, 193, 244, 201, 72, 81,  166},
        {191.0f,        54.66666794f,  52.33333206f,  122.16665649f, 72.16667175f,  125.83332825f,
         53.33332825f,  89.66666412f,  199.33332825f, 150.66665649f, 109.0f,        45.0f,
         100.0f,        120.66665649f, 81.16666412f,  49.33333588f,  132.33334351f, 117.33332825f,
         124.33332825f, 114.0f,        135.66667175f, 118.83333588f, 101.16667175f, 161.83332825f,
         113.33332825f, 88.33332825f,  188.0f,        131.33334351f, 172.33334351f, 172.33332825f,
         106.33333588f, 151.0f,        163.5f,        81.33332825f,  129.66665649f, 154.66667175f});
}

std::string read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot read " + path); }
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

ninfer::MessagePart text_part(std::string text) {
    ninfer::MessagePart part;
    part.text = std::move(text);
    return part;
}

ninfer::MessagePart image_part() {
    ninfer::MessagePart part;
    part.kind = ninfer::MessagePartKind::Media;
    return part;
}

constexpr int kImg = 10, kBreak = 12, kEnd = 13;

// The ids of an image of `columns` x `rows` merged tokens.
std::vector<int> image_ids(std::uint32_t columns, std::uint32_t rows) {
    std::vector<int> ids;
    for (std::uint32_t r = 0; r < rows; ++r) {
        ids.insert(ids.end(), columns, kImg);
        ids.push_back(r + 1 == rows ? kEnd : kBreak);
    }
    return ids;
}

bool contains_at(const std::vector<int>& ids, std::size_t at, const std::vector<int>& run) {
    return at + run.size() <= ids.size() &&
           std::equal(run.begin(), run.end(), ids.begin() + static_cast<std::ptrdiff_t>(at));
}

void chat_images(const fe::Tokenizer& tokenizer) {
    // Text then one image: the image goes first (_maybe_put_image_first).
    {
        std::vector<ninfer::ChatMessage> messages(1);
        messages[0].parts = {text_part("Popiš obrázek."), image_part()};
        const std::vector<std::pair<std::uint32_t, std::uint32_t>> grid{{3, 2}};
        const fe::EncodedChat chat = fe::encode_chat(tokenizer, messages, {.images = grid});
        check(chat.image_spans.size() == 1 && chat.image_spans[0].size() == 2,
              "one image of two rows");
        if (chat.image_spans.size() == 1 && chat.image_spans[0].size() == 2) {
            const auto& rows        = chat.image_spans[0];
            const std::size_t first = rows[0].begin;
            check(contains_at(chat.ids, first, image_ids(3, 2)), "[IMG] rows, BREAK, END");
            check(rows[0].count == 3 && rows[1].begin == rows[0].begin + 4 && rows[1].count == 3,
                  "row spans cover the [IMG] runs");
            const std::vector<int> text = tokenizer.encode("Popiš obrázek.");
            check(contains_at(chat.ids, rows[1].begin + 4, text), "the text follows the image");
        }
    }
    // Image, text, image: the order stays; the second image follows the text.
    {
        std::vector<ninfer::ChatMessage> messages(1);
        messages[0].parts = {image_part(), text_part("a"), image_part()};
        const std::vector<std::pair<std::uint32_t, std::uint32_t>> grid{{1, 1}, {2, 1}};
        const fe::EncodedChat chat = fe::encode_chat(tokenizer, messages, {.images = grid});
        check(chat.image_spans.size() == 2, "two images");
        if (chat.image_spans.size() == 2) {
            const std::size_t a = chat.image_spans[0][0].begin;
            const std::size_t b = chat.image_spans[1][0].begin;
            check(a < b && contains_at(chat.ids, a, image_ids(1, 1)) &&
                      contains_at(chat.ids, b, image_ids(2, 1)),
                  "images in order with their own grids");
        }
    }
    // Media outside user messages are refused.
    {
        std::vector<ninfer::ChatMessage> messages(2);
        messages[0].role  = ninfer::ChatRole::System;
        messages[0].parts = {image_part()};
        messages[1].parts = {text_part("x")};
        const std::vector<std::pair<std::uint32_t, std::uint32_t>> grid{{1, 1}};
        bool refused = false;
        try {
            (void)fe::encode_chat(tokenizer, messages, {.images = grid});
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "media in a system message refused");
    }
}

} // namespace

int main() {
    try {
        image_tokens();
        resize_area();
        const char* directory = std::getenv("NINFER_TEST_MISTRAL5_TOKENIZER_DIR");
        if (directory != nullptr && *directory != '\0') {
            const fe::Tokenizer tokenizer(read_file(std::string(directory) + "/tekken.json"));
            chat_images(tokenizer);
        } else {
            std::cout << "note: NINFER_TEST_MISTRAL5_TOKENIZER_DIR is not set, image tokens in "
                         "the chat not checked\n";
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "OK mistral5 vision processor\n";
    return 0;
}
