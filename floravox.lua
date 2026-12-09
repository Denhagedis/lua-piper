-- floravox.lua (drop-in replacement for espeak.lua)
local ffi = require("ffi")

ffi.cdef[[
    typedef struct VgPhonemizer VgPhonemizer;

    VgPhonemizer* vg_phonemizer_open_lang(const char* lang);
    VgPhonemizer* vg_phonemizer_open_dir(const char* dir);
    int vg_phonemize_token(VgPhonemizer* p, const char* token, char* out, size_t cap);
    int vg_phonemize_text(VgPhonemizer* p, const char* text, char* out, size_t cap);
    void vg_phonemizer_free(VgPhonemizer* p);
]]

-- Adjust library name/path if needed (e.g., "./libfloravox_capi.so")
local lib = ffi.load("floravox_capi")

local M = {
    _initialized = false,
    _data_path = nil,
    _current_lang = nil,
    _phonemizer = nil,
    _buf_cap = 512,
    _buf = nil,
}

-- Normalize espeak-style lowercase tags ("en-us") to BCP-47 ("en-US")
local function normalize_lang(lang)
    if not lang or lang == "" then return "en-US" end
    local l, r = lang:match("^([a-zA-Z]+)[%-_]([a-zA-Z]+)$")
    if l and r then
        return l:lower() .. "-" .. r:upper()
    end
    return lang
end

-- Generates a unique, fixed-length pronounceable tag (e.g., "xqxaab", "xqxaac")
local function make_tag(id)
    local chars = { "xqx" }
    local n = id
    for i = 1, 4 do
        chars[i + 1] = string.char(97 + (n % 26))
        n = math.floor(n / 26)
    end
    return table.concat(chars)
end

-- Low-level wrapper around vg_phonemize_text with automatic buffer growth
local function call_vg_text(p, text)
    if not M._buf then
        M._buf = ffi.new("char[?]", M._buf_cap)
    end

    local needed = lib.vg_phonemize_text(p, text, M._buf, M._buf_cap)
    if needed < 0 then
        error("floravox: invalid arguments passed to vg_phonemize_text")
    elseif needed >= M._buf_cap then
        M._buf_cap = needed + 1
        M._buf = ffi.new("char[?]", M._buf_cap)
        lib.vg_phonemize_text(p, text, M._buf, M._buf_cap)
    end

    return ffi.string(M._buf)
end

-- Splits text into sentences and preserves clause/sentence punctuation like espeak
local function phonemize_sentences(p, text)
    local sentences = {}
    local current = {}

    -- Break text into chunks ending at sentence (. ? !) or clause (, : ;) punctuation
    local pos = 1
    local len = #text
    while pos <= len do
        local s_idx, e_idx, chunk, punct = text:find("([^%.%?%!%,%:%;]+)([%.%?%!%,%:%;]+%s*)", pos)
        if not s_idx then
            chunk = text:sub(pos)
            punct = ""
            pos = len + 1
        else
            pos = e_idx + 1
        end

        local trimmed = chunk:match("^%s*(.-)%s*$")
        if trimmed ~= "" then
            local ipa = call_vg_text(p, trimmed)
            table.insert(current, ipa)
        end

        if punct ~= "" then
            local p_char = punct:sub(1, 1)
            if p_char == "." or p_char == "?" or p_char == "!" then
                table.insert(current, p_char)
                local sent = table.concat(current):match("^%s*(.-)%s*$")
                if sent ~= "" then
                    table.insert(sentences, sent)
                end
                current = {}
            else
                -- Clause punctuation (comma, colon, semicolon) gets a trailing space
                table.insert(current, p_char .. " ")
            end
        end
    end

    -- Flush any trailing clause without sentence terminator
    if #current > 0 then
        local sent = table.concat(current):match("^%s*(.-)%s*$")
        if sent ~= "" then
            table.insert(sentences, sent)
        end
    end

    return sentences
end

--- Initialize the phonemizer module.
---@param data_path string|nil Optional local directory containing a lexicon bundle
---@return number status Returns 22050 (dummy sample rate for espeak drop-in compatibility)
function M.init(data_path)
    if M._initialized then return 0 end
    M._data_path = data_path
    M._initialized = true
    return 22050
end

--- Convert UTF-8 text into a list of IPA sentence strings (supports [[raw ipa]])
---@param text string Input text
---@param lang string|nil Language/voice code (defaults to "en-us")
---@return string[] sentences
function M.phonemize(text, lang)
    if not M._initialized then M.init() end
    lang = normalize_lang(lang)

    if M._current_lang ~= lang or M._phonemizer == nil then
        if M._phonemizer ~= nil then
            lib.vg_phonemizer_free(M._phonemizer)
            M._phonemizer = nil
        end

        local p
        if M._data_path and M._data_path ~= "" then
            -- Try <data_path>/<lang> first, falling back to <data_path> directly
            local lang_dir = M._data_path:gsub("/+$", "") .. "/" .. lang
            p = lib.vg_phonemizer_open_dir(lang_dir)
            if p == nil then
                p = lib.vg_phonemizer_open_dir(M._data_path)
            end
        else
            p = lib.vg_phonemizer_open_lang(lang)
        end

        if p == nil then
            error("Failed to open floravox phonemizer for language: " .. tostring(lang))
        end

        M._phonemizer = p
        M._current_lang = lang
    end

    -- 1. Mask [[raw ipa]] blocks with pronounceable nonce tags
    local raw_ipa = {}
    local masked = text:gsub("%[%[(.-)%]%]", function(ipa)
        local id = #raw_ipa + 1
        raw_ipa[id] = ipa:match("^%s*(.-)%s*$")
        return " " .. make_tag(id) .. " "
    end)

    -- 2. Phonemize and split into sentences
    local sentences = phonemize_sentences(M._phonemizer, masked)

    -- 3. Unmask [[raw ipa]] blocks back into the phonemized output
    for id, ipa in ipairs(raw_ipa) do
        local tag_ipa = call_vg_text(M._phonemizer, make_tag(id)):gsub("%W", "%%%0")
        for i, sent in ipairs(sentences) do
            sentences[i] = sent:gsub(tag_ipa, function() return ipa end, 1)
        end
    end

    return sentences
end

--- Free active phonemizer handles and reset module state.
function M.terminate()
    if M._phonemizer ~= nil then
        lib.vg_phonemizer_free(M._phonemizer)
        M._phonemizer = nil
    end
    M._initialized = false
    M._current_lang = nil
    M._data_path = nil
end

return M
