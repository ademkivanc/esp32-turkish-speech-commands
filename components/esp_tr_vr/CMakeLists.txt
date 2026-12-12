idf_build_get_property(idf_path IDF_PATH)
if(EXISTS "${idf_path}/components/esp_driver_i2s")
    set(TR_VR_I2S_REQ esp_driver_i2s)
else()
    set(TR_VR_I2S_REQ driver)
endif()

idf_component_register(
    SRCS
        "src/tr_vr_fbank.cpp"
        "src/tr_vr_vad.cpp"
        "src/tr_vr_normalizer.cpp"
        "src/tr_vr_vocab.cpp"
        "src/tr_vr_ctc_decoder.cpp"
        "src/tr_vr_i2s.cpp"
        "src/tr_vr_ctc_engine.cpp"
        "src/esp_tr_vr.cpp"
    INCLUDE_DIRS
        "include"
    PRIV_INCLUDE_DIRS
        "src"
    REQUIRES
        esp-dl
        esp-dsp
        ${TR_VR_I2S_REQ}
        esp_timer
        freertos
)
