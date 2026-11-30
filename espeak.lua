-- espeak.lua
local ffi = require("ffi")
local bit = require("bit")

ffi.cdef[[
    typedef enum {
        ESPEAK_AUDIO_OUTPUT_PLAYBACK = 0,
        ESPEAK_AUDIO_OUTPUT_RETRIEVAL = 1,
        ESPEAK_AUDIO_OUTPUT_SYNCHRONOUS = 2,
        ESPEAK_AUDIO_OUTPUT_SYNCH_PLAYBACK = 3
    } espeak_AUDIO_OUTPUT;

    int espeak_Initialize(espeak_AUDIO_OUTPUT output, int buflength, const char *path, int options);
    int espeak_SetVoiceByName(const char *name);
    const char *espeak_TextToPhonemesWithTerminator(const void **textptr, int textmode, int phonememode, int *terminator);
    int espeak_Terminate(void);
]]

local lib = ffi.load("espeak-ng")

local espeakCHARS_UTF8       = 1
local espeakPHONEMES_IPA     = 0x02
local AUDIO_OUTPUT_RETRIEVAL = 1

-- Terminator constants matching piper-phonemize/src/phonemize.cpp
local CLAUSE_TYPE_SENTENCE = 0x00080000
local TERMINATOR_MAP = {
    [40 + 0x00000000 + 0x00080000] = ".",  -- CLAUSE_PERIOD
    [40 + 0x00002000 + 0x00080000] = "?",  -- CLAUSE_QUESTION
    [40 + 0x00003000 + 0x00080000] = "!",  -- CLAUSE_EXCLAMATION
    [20 + 0x00001000 + 0x00040000] = ", ", -- CLAUSE_COMMA
    [30 + 0x00000000 + 0x00040000] = ": ", -- CLAUSE_COLON
    [30 + 0x00001000 + 0x00040000] = "; ", -- CLAUSE_SEMICOLON
}

local M = {
    _initialized = false,
    _current_lang = nil,
}

function M.init(data_path)
    if M._initialized then return 0 end
    local sample_rate = lib.espeak_Initialize(AUDIO_OUTPUT_RETRIEVAL, 0, data_path, 0)
    if sample_rate == -1 then
        error("Failed to initialize espeak-ng. Check if espeak-ng-data is installed.")
    end
    M._initialized = true
    return sample_rate
end
-- Generates a unique, fixed-length pronounceable tag (e.g., "xqxaab", "xqxaac")
-- Fixed length ensures no tag's IPA is ever a prefix/substring of another tag's IPA.
local function make_tag(id)
    local chars = { "xqx" }
    local n = id
    for i = 1, 4 do
        chars[i + 1] = string.char(97 + (n % 26)) -- 'a'..'z'
        n = math.floor(n / 26)
    end
    return table.concat(chars)
end

local function phonemize_sentences(text)
    local c_str = ffi.cast("const char *", text)
    local text_ptr = ffi.new("const void *[1]", { c_str })
    local terminator = ffi.new("int[1]")

    local sentences = {}
    local current = {}

    while text_ptr[0] ~= nil do
        local chunk = lib.espeak_TextToPhonemesWithTerminator(
            text_ptr, espeakCHARS_UTF8, espeakPHONEMES_IPA, terminator
        )
        if chunk ~= nil then
            -- Strip (lang) flags just like Piper does
            local ipa = ffi.string(chunk):gsub("%b()", "")
            table.insert(current, ipa)
        end

        local term = terminator[0]
        local punct = TERMINATOR_MAP[bit.band(term, 0x000FFFFF)]
        if punct then
            table.insert(current, punct)
        end

        -- End of sentence: flush into sentences list
        if bit.band(term, CLAUSE_TYPE_SENTENCE) == CLAUSE_TYPE_SENTENCE then
            local sent = table.concat(current):match("^%s*(.-)%s*$")
            if sent ~= "" then
                table.insert(sentences, sent)
            end
            current = {}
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

--- Convert UTF-8 text into a list of IPA sentence strings (supports [[raw ipa]])
---@param text string Input text
---@param lang string|nil Language/voice code (defaults to "en-us")
---@return string[] sentences
function M.phonemize(text, lang)
    if not M._initialized then M.init() end
    lang = lang or "en-us"

    if M._current_lang ~= lang then
        local res = lib.espeak_SetVoiceByName(lang)
        if res ~= 0 then
            error("Failed to set espeak voice: " .. tostring(lang))
        end
        M._current_lang = lang
    end

    local raw_ipa = {}
    local masked = text:gsub("%[%[(.-)%]%]", function(ipa)
        local id = #raw_ipa + 1
        raw_ipa[id] = ipa:match("^%s*(.-)%s*$")
        return " " .. make_tag(id) .. " "
    end)

    local sentences = phonemize_sentences(masked)

    for id, ipa in ipairs(raw_ipa) do
        local tag_ipa = phonemize_sentences(make_tag(id))[1]:gsub("%W", "%%%0")
        for i, sent in ipairs(sentences) do
            sentences[i] = sent:gsub(tag_ipa, function() return ipa end, 1)
        end
    end

    return sentences
end

function M.terminate()
    if M._initialized then
        lib.espeak_Terminate()
        M._initialized = false
        M._current_lang = nil
    end
end

return M
