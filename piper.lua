local ffi = require("ffi")
local bit = require("bit")
local espeak = require("espeak")

ffi.cdef[[
    typedef struct OrtSession OrtSession;
    int piper_init(void);
    OrtSession* piper_load_model(const char* model_path);
    void piper_free_model(OrtSession* session);
    float* piper_infer(OrtSession* session, const int64_t* phoneme_ids, int64_t num_ids,
                       float noise_scale, float length_scale, float noise_w, int64_t* out_samples);
    void piper_free_audio(float* ptr);

    #pragma pack(push, 1)
    typedef struct {
        char     riff[4];
        uint32_t file_size;
        char     wave[4];
        char     fmt[4];
        uint32_t fmt_size;
        uint16_t audio_format;
        uint16_t num_channels;
        uint32_t sample_rate;
        uint32_t byte_rate;
        uint16_t block_align;
        uint16_t bits_per_sample;
        char     data[4];
        uint32_t data_size;
    } wav_header_t;
    #pragma pack(pop)
]]

local ort_lib = ffi.load("./libs/libpiper_ort.so")
assert(ort_lib.piper_init() == 0, "Failed to initialize ONNX Runtime")

-- Internal Helpers -----------------------------------------------------------

local function codepoint_to_utf8(cp)
    if cp <= 0x7F then
        return string.char(cp)
    elseif cp <= 0x7FF then
        return string.char(
            bit.bor(0xC0, bit.rshift(cp, 6)),
            bit.bor(0x80, bit.band(cp, 0x3F))
        )
    elseif cp <= 0xFFFF then
        return string.char(
            bit.bor(0xE0, bit.rshift(cp, 12)),
            bit.bor(0x80, bit.band(bit.rshift(cp, 6), 0x3F)),
            bit.bor(0x80, bit.band(cp, 0x3F))
        )
    else
        return string.char(
            bit.bor(0xF0, bit.rshift(cp, 18)),
            bit.bor(0x80, bit.band(bit.rshift(cp, 12), 0x3F)),
            bit.bor(0x80, bit.band(bit.rshift(cp, 6), 0x3F)),
            bit.bor(0x80, bit.band(cp, 0x3F))
        )
    end
end

local function unescape_json_key(str)
    str = str:gsub("\\u(%x%x%x%x)", function(hex)
        return codepoint_to_utf8(tonumber(hex, 16))
    end)
    return (str:gsub('\\"', '"'):gsub("\\\\", "\\"))
end

local function load_piper_config(json_path)
    local f = assert(io.open(json_path, "rb"))
    local content = f:read("*a")
    f:close()

    local config = {
        phoneme_id_map = {},
        sample_rate  = tonumber(content:match('"sample_rate"%s*:%s*(%d+)')) or 22050,
        noise_scale  = tonumber(content:match('"noise_scale"%s*:%s*([%d%.]+)')) or 0.667,
        length_scale = tonumber(content:match('"length_scale"%s*:%s*([%d%.]+)')) or 1.0,
        noise_w      = tonumber(content:match('"noise_w"%s*:%s*([%d%.]+)')) or 0.8,
        espeak_voice = content:match('"voice"%s*:%s*"([^"]+)"') or "en-us"
    }

    local map_start = assert(content:find('"phoneme_id_map"%s*:%s*{'), "Missing phoneme_id_map in " .. json_path)
    local brace_start = content:find("{", map_start)
    local depth, map_end = 0, nil

    for i = brace_start, #content do
        local c = content:sub(i, i)
        if c == "{" then
            depth = depth + 1
        elseif c == "}" then
            depth = depth - 1
            if depth == 0 then map_end = i; break end
        end
    end

    local map_body = content:sub(brace_start + 1, map_end - 1)
    local pos = 1

    while pos <= #map_body do
        local q_start = map_body:find('"', pos)
        if not q_start then break end

        local q_end = q_start + 1
        while q_end <= #map_body do
            local ch = map_body:sub(q_end, q_end)
            if ch == "\\" then q_end = q_end + 2
            elseif ch == '"' then break
            else q_end = q_end + 1 end
        end

        local key = unescape_json_key(map_body:sub(q_start + 1, q_end - 1))
        local _, arr_end, arr_content = map_body:find("%s*:%s*%[([^%]]+)%]", q_end + 1)

        if arr_content then
            local ids = {}
            for num in arr_content:gmatch("%d+") do
                table.insert(ids, tonumber(num))
            end
            config.phoneme_id_map[key] = ids
            pos = arr_end + 1
        else
            pos = q_end + 1
        end
    end

    return config
end

local function phonemes_to_ids(ipa_str, phoneme_id_map)
    local ids = {}
    for _, id in ipairs(phoneme_id_map["^"] or {1}) do table.insert(ids, id) end
    table.insert(ids, 0)

    for char in ipa_str:gmatch("[%z\1-\127\194-\244][\128-\191]*") do
        local mapped = phoneme_id_map[char]
        if mapped then
            for _, id in ipairs(mapped) do table.insert(ids, id) end
            table.insert(ids, 0)
        end
    end

    for _, id in ipairs(phoneme_id_map["$"] or {2}) do table.insert(ids, id) end
    return ids
end

local function encode_wav_bytes(float_ptr, count, sample_rate)
    local data_bytes = count * 2
    local header = ffi.new("wav_header_t", {
        riff            = "RIFF",
        file_size       = 36 + data_bytes,
        wave            = "WAVE",
        fmt             = "fmt ",
        fmt_size        = 16,
        audio_format    = 1,
        num_channels    = 1,
        sample_rate     = sample_rate,
        byte_rate       = sample_rate * 2,
        block_align     = 2,
        bits_per_sample = 16,
        data            = "data",
        data_size       = data_bytes
    })

    local pcm = ffi.new("int16_t[?]", count)
    for i = 0, count - 1 do
        local s = math.max(-1.0, math.min(1.0, float_ptr[i]))
        pcm[i] = math.floor(s * 32767)
    end

    return ffi.string(header, ffi.sizeof(header)) .. ffi.string(pcm, data_bytes)
end

-- Module & Model Class -------------------------------------------------------

local Piper = {}
local PiperModel = {}
PiperModel.__index = PiperModel

function Piper.load(model_path, json_path)
    json_path = json_path or (model_path .. ".json")
    local config = load_piper_config(json_path)
    local raw_session = assert(ort_lib.piper_load_model(model_path), "Failed to load ONNX model: " .. model_path)

    local self = setmetatable({
        session = ffi.gc(raw_session, ort_lib.piper_free_model),
        config  = config
    }, PiperModel)

    return self
end

function PiperModel:unload()
    if self.session ~= nil then
        ffi.gc(self.session, nil)
        ort_lib.piper_free_model(self.session)
        self.session = nil
    end
end
function PiperModel:synthesize_wav_bytes(text, opts)
    assert(self.session ~= nil, "Cannot synthesize: model has been unloaded")
    opts = opts or {}

    local voice            = opts.voice or self.config.espeak_voice
    local noise_scale      = opts.noise_scale or self.config.noise_scale
    local length_scale     = opts.length_scale or self.config.length_scale
    local noise_w          = opts.noise_w or self.config.noise_w
    local sentence_silence = opts.sentence_silence or 0.2 -- seconds of silence between sentences

    local sentences = espeak.phonemize(text, voice)
    local pcm_chunks = {}
    local total_samples = 0
    local silence_samples = math.floor(self.config.sample_rate * sentence_silence)
    local silence_bytes = string.rep("\0", silence_samples * 2)

    for idx, ipa_str in ipairs(sentences) do
        local id_list = phonemes_to_ids(ipa_str, self.config.phoneme_id_map)
        local c_ids = ffi.new("int64_t[?]", #id_list, id_list)
        local out_samples = ffi.new("int64_t[1]")

        local audio_ptr = ort_lib.piper_infer(
            self.session, c_ids, #id_list,
            noise_scale, length_scale, noise_w, out_samples
        )
        assert(audio_ptr ~= nil, "ONNX Runtime inference failed")

        local count = tonumber(out_samples[0])
        local pcm = ffi.new("int16_t[?]", count)
        for i = 0, count - 1 do
            local s = math.max(-1.0, math.min(1.0, audio_ptr[i]))
            pcm[i] = math.floor(s * 32767)
        end

        ort_lib.piper_free_audio(audio_ptr)

        table.insert(pcm_chunks, ffi.string(pcm, count * 2))
        total_samples = total_samples + count

        -- Add silence gap between sentences (not after the last one)
        if idx < #sentences and silence_samples > 0 then
            table.insert(pcm_chunks, silence_bytes)
            total_samples = total_samples + silence_samples
        end
    end

    -- Build single 44-byte WAV header for the combined PCM stream
    local data_bytes = total_samples * 2
    local header = ffi.new("wav_header_t", {
        riff            = "RIFF",
        file_size       = 36 + data_bytes,
        wave            = "WAVE",
        fmt             = "fmt ",
        fmt_size        = 16,
        audio_format    = 1,
        num_channels    = 1,
        sample_rate     = self.config.sample_rate,
        byte_rate       = self.config.sample_rate * 2,
        block_align     = 2,
        bits_per_sample = 16,
        data            = "data",
        data_size       = data_bytes
    })

    return ffi.string(header, ffi.sizeof(header)) .. table.concat(pcm_chunks)
end

function PiperModel:save_wav(filename, text, opts)
    local wav_bytes = self:synthesize_wav_bytes(text, opts)
    local f = assert(io.open(filename, "wb"))
    f:write(wav_bytes)
    f:close()
end

return Piper
