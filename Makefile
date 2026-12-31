CXX ?= g++
# RKNPU2 headers/runtime are proprietary and not committed; see 3rdparty/README.md.
RKNN_INCLUDE_DIR ?= 3rdparty
RKNN_LIB_DIR ?= 3rdparty/rknn_lib
# RK3588 big cores are Cortex-A76; -mcpu enables NEON auto-vectorization.
CXXFLAGS ?= -O3 -mcpu=cortex-a76 -std=c++17 -Wall -Wextra -I$(RKNN_INCLUDE_DIR) -MMD -MP
LDFLAGS ?= -lpthread -ldl

LDLIBS += -L$(RKNN_LIB_DIR) -lrknnrt

TARGET := build/yolo_rk_cpp
SRCS := $(wildcard src/*.cpp)
OBJS := $(patsubst src/%.cpp,build/obj/%.o,$(SRCS))
DEPS := $(OBJS:.o=.d)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(OBJS) | build
	$(CXX) $(OBJS) -o $@ $(LDFLAGS) $(LDLIBS)

build/obj/%.o: src/%.cpp | build/obj
	$(CXX) $(CXXFLAGS) -c $< -o $@

build build/obj:
	mkdir -p $@

clean:
	rm -rf build

-include $(DEPS)
