CXX      := clang++
OBJCXX   := clang++
CXXFLAGS := -std=c++20 -O3 -ffast-math -mcpu=apple-m1 -fobjc-arc -Wall -Wno-unused-function -Isrc
LDFLAGS  := -framework Metal -framework Foundation -framework ImageIO -framework CoreGraphics -framework Accelerate

TARGET   := baremetal
TEST_BIN := test_kernels
TOOL_TEST_BIN := test_tool_parser

SRCS := src/main.mm \
        src/models/qwen4/weights.mm \
        src/models/qwen4/vision.mm \
        src/models/qwen4/engine.mm \
        src/models/flash_next/weights.mm \
        src/models/flash_next/engine.mm \
        src/models/nemochonk/weights.mm \
        src/models/nemochonk/engine.mm \
        src/models/acemusic/weights.mm \
        src/models/acemusic/engine.mm \
        src/models/muse_glimmer/weights.mm \
        src/models/muse_glimmer/engine.mm \
        src/models/minicpmo/weights.mm \
        src/models/minicpmo/omni.mm \
        src/models/minicpmo/engine.mm

HDRS := src/core/types.hpp \
        src/core/json.hpp \
        src/core/tokenizer.hpp \
        src/core/residency.hpp \
        src/core/engine.hpp \
        src/core/http_server.hpp \
        src/models/qwen4/weights.hpp \
        src/models/qwen4/ple_streamer.hpp \
        src/models/qwen4/dflash2.hpp \
        src/models/qwen4/vision.hpp \
        src/models/qwen4/engine.hpp \
        src/models/flash_next/weights.hpp \
        src/models/flash_next/engram.hpp \
        src/models/flash_next/engine.hpp \
        src/models/nemochonk/weights.hpp \
        src/models/nemochonk/engine.hpp \
        src/models/acemusic/dsp.hpp \
        src/models/acemusic/weights.hpp \
        src/models/acemusic/engine.hpp \
        src/models/muse_glimmer/weights.hpp \
        src/models/muse_glimmer/engine.hpp \
        src/models/minicpmo/weights.hpp \
        src/models/minicpmo/omni.hpp \
        src/models/minicpmo/engine.hpp

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(OBJCXX) $(CXXFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

$(TEST_BIN): src/tests/test_kernels.mm src/models/qwen4/kernels.metal src/models/qwen4/kernels_batch.metal src/models/qwen4/kernels_verify.metal src/models/qwen4/dflash2.metal src/models/nemochonk/kernels.metal src/models/acemusic/kernels.metal src/models/acemusic/dsp.hpp src/models/muse_glimmer/kernels.metal src/models/minicpmo/kernels.metal
	$(OBJCXX) $(CXXFLAGS) src/tests/test_kernels.mm -o $(TEST_BIN) $(LDFLAGS)

$(TOOL_TEST_BIN): src/tests/test_tool_parser.mm src/core/json.hpp src/core/tokenizer.hpp src/core/http_server.hpp
	$(OBJCXX) $(CXXFLAGS) src/tests/test_tool_parser.mm -o $(TOOL_TEST_BIN) -framework Foundation

test: $(TEST_BIN) $(TOOL_TEST_BIN)
	./$(TEST_BIN)
	./$(TOOL_TEST_BIN)

app:
	./macos/build_menu_app.sh

clean:
	rm -f $(TARGET) $(TEST_BIN) $(TOOL_TEST_BIN)
	rm -rf BaremetalMenu.app

.PHONY: all test app clean
