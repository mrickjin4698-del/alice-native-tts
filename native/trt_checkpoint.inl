// Included by trt_gpt.cpp so the checkpoint engines share its CUDA buffers,
// error handling and persistent GPT runner.

bool checkpoint_flag_enabled(char const* variable) {
  auto const* value = std::getenv(variable);
  return value && std::strcmp(value, "1") == 0;
}

class CheckpointTrace {
 public:
  CheckpointTrace(char const* kind, char const* stage, bool enabled)
      : kind_(kind), stage_(stage), enabled_(enabled) {}

  ~CheckpointTrace() {
    if (phase_ && std::uncaught_exceptions() == 0) end();
  }

  void begin(char const* phase) {
    if (!enabled_) return;
    end();
    phase_ = phase;
    std::fprintf(stderr, "[alice-tts trt] %s stage=%s phase=%s event=begin\n",
                 kind_, stage_, phase_);
    std::fflush(stderr);
    start_ = std::chrono::steady_clock::now();
  }

  void shape(char const* input, Dims const& dims) {
    if (!enabled_) return;
    std::fprintf(stderr, "[alice-tts trt] %s stage=%s input=%s dims=", kind_, stage_, input);
    for (int32_t i = 0; i < dims.nbDims; ++i) {
      std::fprintf(stderr, "%s%lld", i ? "x" : "", static_cast<long long>(dims.d[i]));
    }
    std::fprintf(stderr, "\n");
  }

  void end() {
    if (!phase_) return;
    auto const elapsed = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start_).count();
    std::fprintf(stderr, "[alice-tts trt] %s stage=%s phase=%s event=end elapsed_ms=%.3f\n",
                 kind_, stage_, phase_, elapsed);
    phase_ = nullptr;
  }

 private:
  char const* kind_;
  char const* stage_;
  bool enabled_;
  char const* phase_{nullptr};
  std::chrono::steady_clock::time_point start_{};
};

struct Range {
  int64_t min, opt, max;
};

Range checkpoint_profile(std::string_view graph, std::string_view input, int axis) {
  if (graph == "g2pw") return axis == 0 ? Range{1, 4, 64} : Range{1, 48, 512};
  if (graph == "bert") return {1, 48, 512};
  if (graph == "ssl") return {800, 51200, 324800};
  if (graph == "spectrogram") return {2048, 96000, 640000};
  if (graph == "sv_embedding") return {800, 48000, 320000};
  if (graph == "vq_encoder") return {2, 150, 1024};
  if (graph == "gpt_encoder") return {1, 128, 512};
  if (graph == "gpt_step") return {1, 1, 1};
  if (graph == "sovits_features") {
    if (input == "refer_spec") return {1, 150, 1024};
    return {1, 48, 512};
  }
  if (graph == "sovits_decode") return {2, 52, 1024};
  fail("unknown TensorRT checkpoint graph profile: " + std::string(graph));
}

EngineContext build_checkpoint_engine(AliceTrtModel const& model) {
  if (!model.stage || (!model.path && (!model.onnx || model.onnx_size == 0))) {
    fail("missing TensorRT checkpoint graph");
  }
  CheckpointTrace trace("init", model.stage, checkpoint_flag_enabled("ALICE_NATIVE_TTS_LOAD_TRACE"));
  trace.begin("builder");
  check_cuda(cudaSetDevice(0), "cudaSetDevice");
  std::string const stage(model.stage);
  std::unique_ptr<IBuilder> builder(createInferBuilder(g_logger));
  if (!builder) fail("TensorRT builder creation failed");
  std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(0U));
  if (!network) fail("TensorRT network creation failed");
  std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
  if (!config) fail("TensorRT builder config creation failed");
  config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, 2ULL * 1024 * 1024 * 1024);
  config->clearFlag(BuilderFlag::kTF32);
  config->setBuilderOptimizationLevel(model.optimization_level);
  config->setMaxAuxStreams(0);
  if (checkpoint_flag_enabled("ALICE_NATIVE_TTS_LOAD_TRACE")) {
    std::fprintf(stderr, "[alice-tts trt] builder stage=%s level=%d\n",
                 model.stage, model.optimization_level);
  }

  trace.begin("parse");
  std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, g_logger));
  if (!parser) fail("TensorRT ONNX parser creation failed");
  bool parsed;
  if (model.path) {
    parsed = parser->parseFromFile(model.path, static_cast<int32_t>(ILogger::Severity::kERROR));
  } else {
    if (!parser->loadModelProto(model.onnx, model.onnx_size)) {
      fail("could not load TensorRT topology for " + stage + parser_errors(*parser));
    }
    for (size_t i = 0; i < model.weight_count; ++i) {
      auto const& initializer = model.weights[i];
      if (!parser->loadInitializer(initializer.name, initializer.data, initializer.bytes)) {
        fail("could not bind " + stage + " initializer " + initializer.name + parser_errors(*parser));
      }
    }
    parsed = parser->parseModelProto();
  }
  if (!parsed) fail("TensorRT could not parse " + stage + parser_errors(*parser));

  trace.begin("profile");
  bool dynamic = false;
  auto* profile = builder->createOptimizationProfile();
  if (!profile) fail("TensorRT optimization profile creation failed");
  for (int32_t index = 0; index < network->getNbInputs(); ++index) {
    auto const* input = network->getInput(index);
    char const* name = input->getName();
    auto const dims = input->getDimensions();
    if (input->isShapeTensor()) {
      fail("unexpected shape input in " + stage + ": " + name);
    }
    if (has_dynamic_dimension(dims)) {
      dynamic = true;
      auto minimum = dims, optimum = dims, maximum = dims;
      for (int32_t axis = 0; axis < dims.nbDims; ++axis) {
        if (dims.d[axis] >= 0) continue;
        auto const range = checkpoint_profile(stage, name, axis);
        minimum.d[axis] = range.min;
        optimum.d[axis] = range.opt;
        maximum.d[axis] = range.max;
      }
      if (!profile->setDimensions(name, OptProfileSelector::kMIN, minimum) ||
          !profile->setDimensions(name, OptProfileSelector::kOPT, optimum) ||
          !profile->setDimensions(name, OptProfileSelector::kMAX, maximum)) {
        fail("invalid dimensions for " + stage + "/" + name);
      }
    }
  }
  if (dynamic && config->addOptimizationProfile(profile) < 0) {
    fail("TensorRT rejected the profile for " + stage);
  }

  // The plan contains weights. Keep it in memory until deserialization.
  std::fprintf(stderr, "[alice-tts] building TensorRT stage %s in memory\n", model.stage);
  trace.begin("build");
  std::unique_ptr<IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
  if (!plan) fail("TensorRT could not build the engine for " + stage);
  trace.begin("deserialize");
  EngineContext result;
  result.runtime.reset(createInferRuntime(g_logger));
  if (!result.runtime) fail("TensorRT runtime creation failed");
  result.engine.reset(result.runtime->deserializeCudaEngine(plan->data(), plan->size()));
  if (!result.engine) fail("TensorRT could not deserialize " + stage);
  trace.begin("context");
  result.context.reset(result.engine->createExecutionContext());
  if (!result.context) fail("TensorRT could not create the context for " + stage);
  trace.begin("release_builder");
  return result;
}

enum class TensorType : int32_t { f32 = 1, i64, i32, f16, boolean };

TensorType checkpoint_tensor_type(DataType type) {
  switch (type) {
    case DataType::kFLOAT: return TensorType::f32;
    case DataType::kINT64: return TensorType::i64;
    case DataType::kINT32: return TensorType::i32;
    case DataType::kHALF: return TensorType::f16;
    case DataType::kBOOL: return TensorType::boolean;
    default: fail("unsupported TensorRT checkpoint binding type");
  }
}

size_t checkpoint_tensor_bytes(Dims const& dims, DataType type) {
  if (dims.nbDims < 0 || dims.nbDims > 8) fail("invalid TensorRT checkpoint rank");
  size_t bytes = type == DataType::kINT32 ? 4 : type == DataType::kBOOL ? 1 : element_size(type);
  for (int32_t axis = 0; axis < dims.nbDims; ++axis) {
    auto const size = dims.d[axis];
    if (size < 0 || (size > 0 && static_cast<uint64_t>(size) > std::numeric_limits<size_t>::max() / std::max(bytes, size_t{1}))) {
      fail("invalid TensorRT checkpoint shape");
    }
    bytes *= static_cast<size_t>(size);
  }
  return bytes;
}

struct CheckpointPort final : IOutputAllocator {
  CheckpointPort(char const* key, DataType dtype, TensorLocation placement)
      : name(key), type(dtype), location(placement) {}

  void reserve_host(size_t bytes) {
    if (bytes > host.size()) host.allocate(bytes);
  }

  void* reallocateOutput(char const*, void*, uint64_t bytes, uint64_t alignment) noexcept override {
    auto* memory = device.get();
    return bytes <= device.size() && reinterpret_cast<uintptr_t>(memory) % alignment == 0 ? memory : nullptr;
  }

  void notifyShape(char const*, Dims const& dims) noexcept override {
    shape = dims;
  }

  std::string name;
  DataType type;
  TensorLocation location;
  DeviceBuffer device;
  PinnedBuffer host;
  Dims shape{};
};

class CheckpointRunner {
 public:
  explicit CheckpointRunner(AliceTrtModel const& model)
      : graph_(build_checkpoint_engine(model)), stage_(model.stage),
        trace_first_(checkpoint_flag_enabled("ALICE_NATIVE_TTS_TRT_TRACE_STAGES")) {
    auto& engine = *graph_.engine;
    for (int32_t i = 0; i < engine.getNbIOTensors(); ++i) {
      auto const* name = engine.getIOTensorName(i);
      if (engine.getTensorFormat(name) != TensorFormat::kLINEAR) {
        fail(std::string("expected linear TensorRT tensor for ") + name);
      }
      auto const type = engine.getTensorDataType(name);
      checkpoint_tensor_type(type);
      auto& ports = engine.getTensorIOMode(name) == TensorIOMode::kINPUT ? inputs_ : outputs_;
      ports.push_back(std::make_unique<CheckpointPort>(name, type, engine.getTensorLocation(name)));
    }
  }

  void run(AliceTrtTensor const* input, size_t input_count,
           AliceTrtTensor* output, size_t output_count) {
    if (!input || !output || input_count != inputs_.size() || output_count != outputs_.size()) {
      fail("invalid TensorRT checkpoint bindings");
    }
    check_cuda(cudaSetDevice(0), "cudaSetDevice");
    auto const stream = stream_.get();
    try {
      CheckpointTrace trace("run", stage_.c_str(), std::exchange(trace_first_, false));
      execute(input, input_count, output, output_count, trace);
    } catch (...) {
      cudaStreamSynchronize(stream);
      throw;
    }
  }

 private:
  static CheckpointPort& find(std::vector<std::unique_ptr<CheckpointPort>> const& ports,
                              char const* name) {
    if (name) {
      for (auto const& port : ports) if (port->name == name) return *port;
    }
    fail("unknown TensorRT checkpoint tensor");
  }

  void execute(AliceTrtTensor const* input, size_t input_count,
               AliceTrtTensor* output, size_t output_count, CheckpointTrace& trace) {
    trace.begin("bind");
    auto& context = *graph_.context;
    auto const stream = stream_.get();
    for (size_t i = 0; i < input_count; ++i) {
      auto const& tensor = input[i];
      auto& port = find(inputs_, tensor.name);
      if (tensor.rank > 8 || tensor.type != static_cast<int32_t>(checkpoint_tensor_type(port.type)) ||
          (!tensor.data && tensor.bytes != 0)) {
        fail("invalid TensorRT input type or rank for " + port.name);
      }
      Dims dims{};
      dims.nbDims = static_cast<int32_t>(tensor.rank);
      std::copy_n(tensor.shape, tensor.rank, dims.d);
      trace.shape(tensor.name, dims);
      if (checkpoint_tensor_bytes(dims, port.type) != tensor.bytes) {
        fail("invalid TensorRT input size for " + port.name);
      }
      set_static_input_shape(graph_, tensor.name, dims);
      if (port.location == TensorLocation::kHOST) {
        port.reserve_host(std::max(tensor.bytes, size_t{1}));
        if (tensor.bytes) std::memcpy(port.host.get(), tensor.data, tensor.bytes);
        set_address(context, tensor.name, port.host.get());
      } else {
        port.device.reserve(std::max(tensor.bytes, size_t{1}));
        if (tensor.bytes) {
          check_cuda(cudaMemcpyAsync(port.device.get(), tensor.data, tensor.bytes,
                                    cudaMemcpyHostToDevice, stream), "copy TensorRT input");
        }
        set_address(context, tensor.name, port.device.get());
      }
    }
    trace.begin("shapes");
    char const* missing = nullptr;
    auto const unresolved = context.inferShapes(1, &missing);
    if (unresolved != 0) {
      fail(std::string("TensorRT could not infer checkpoint shapes") + (missing ? std::string(": ") + missing : ""));
    }
    bool dynamic_outputs = false;
    for (size_t i = 0; i < output_count; ++i) {
      auto& port = find(outputs_, output[i].name);
      auto const* name = port.name.c_str();
      port.shape = context.getTensorShape(name);
      bool const dynamic = has_dynamic_dimension(port.shape);
      if (port.location != TensorLocation::kDEVICE) fail("unexpected host TensorRT output: " + port.name);
      size_t bytes;
      if (dynamic) {
        auto const maximum = context.getMaxOutputSize(name);
        if (maximum < 0) fail("missing TensorRT output size bound: " + port.name);
        bytes = static_cast<size_t>(maximum);
        dynamic_outputs = true;
      } else {
        bytes = checkpoint_tensor_bytes(port.shape, port.type);
      }
      port.device.reserve(std::max(bytes, size_t{1}));
      check_trt(context.setOutputAllocator(name, dynamic ? &port : nullptr), "setOutputAllocator");
      set_address(context, name, port.device.get());
    }
    trace.begin("enqueue");
    check_trt(context.enqueueV3(stream), "checkpoint enqueueV3");
    trace.begin("output");
    if (dynamic_outputs) check_cuda(cudaStreamSynchronize(stream), "resolve TensorRT output shapes");
    for (size_t i = 0; i < output_count; ++i) {
      auto& tensor = output[i];
      auto& port = find(outputs_, tensor.name);
      auto const bytes = checkpoint_tensor_bytes(port.shape, port.type);
      if (bytes > port.device.size()) fail("TensorRT checkpoint output exceeded its size bound");
      port.reserve_host(std::max(bytes, size_t{1}));
      if (bytes) {
        check_cuda(cudaMemcpyAsync(port.host.get(), port.device.get(), bytes,
                                  cudaMemcpyDeviceToHost, stream), "copy TensorRT output");
      }
      tensor.data = port.host.get();
      tensor.bytes = bytes;
      tensor.rank = static_cast<size_t>(port.shape.nbDims);
      tensor.type = static_cast<int32_t>(checkpoint_tensor_type(port.type));
      std::copy_n(port.shape.d, tensor.rank, tensor.shape);
    }
    check_cuda(cudaStreamSynchronize(stream), "synchronize TensorRT checkpoint graph");
    trace.end();
  }

  EngineContext graph_;
  CudaStream stream_;
  std::vector<std::unique_ptr<CheckpointPort>> inputs_, outputs_;
  std::string stage_;
  bool trace_first_;
};
