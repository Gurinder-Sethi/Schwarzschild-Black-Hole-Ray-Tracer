CXX      := g++
CXXFLAGS := -O3 -std=c++17 -fopenmp -Wall -Wextra -Isrc

BUILD_DIR := build
HEADERS   := src/geodesic.hpp src/disk.hpp src/postprocess.hpp
TARGETS := $(BUILD_DIR)/blackhole_raytrace $(BUILD_DIR)/render $(BUILD_DIR)/disk $(BUILD_DIR)/doppler $(BUILD_DIR)/final $(BUILD_DIR)/animate


.PHONY: all test clean

all: $(TARGETS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%: src/%.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD_DIR)/test_physics: tests/test_physics.cpp $(HEADERS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $< -o $@

test: $(BUILD_DIR)/test_physics
	./$(BUILD_DIR)/test_physics

clean:
	rm -rf $(BUILD_DIR)
