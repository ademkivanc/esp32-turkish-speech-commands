idf_build_get_property(idf_path IDF_PATH)
if(EXISTS "${idf_path}/components/esp_driver_gpio")
    set(DEMO_GPIO_REQ esp_driver_gpio)
else()
    set(DEMO_GPIO_REQ driver)
endif()

idf_component_register(
    SRCS "main.cpp"
    INCLUDE_DIRS "."
    REQUIRES esp_tr_vr ${DEMO_GPIO_REQ}
)

# Optional boot self-test: drop a 16 kHz mono int16 clip at selftest/kirmizi.pcm to enable it.
# (Embedded by hand: PlatformIO does not handle EMBED_FILES.)
set(TR_SELFTEST_PCM "${CMAKE_CURRENT_LIST_DIR}/selftest/kirmizi.pcm")
if(EXISTS "${TR_SELFTEST_PCM}")
set(TR_SELFTEST_ASM "${CMAKE_CURRENT_BINARY_DIR}/kirmizi.pcm.S")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${TR_SELFTEST_PCM}")
execute_process(
    COMMAND "${CMAKE_COMMAND}"
        -D "DATA_FILE=${TR_SELFTEST_PCM}"
        -D "SOURCE_FILE=${TR_SELFTEST_ASM}"
        -D "FILE_TYPE=BINARY"
        -P "${idf_path}/tools/cmake/scripts/data_file_embed_asm.cmake"
    RESULT_VARIABLE TR_SELFTEST_RES
)
if(NOT TR_SELFTEST_RES EQUAL 0)
    message(FATAL_ERROR "Failed to embed ${TR_SELFTEST_PCM}")
endif()
target_sources(${COMPONENT_LIB} PRIVATE "${TR_SELFTEST_ASM}")
target_compile_definitions(${COMPONENT_LIB} PRIVATE HAVE_SELFTEST_PCM=1)
endif()

set(TR_CTC_MODEL_PATH "${CMAKE_CURRENT_LIST_DIR}/models/turkish_ctc.espdl")

if(EXISTS "${TR_CTC_MODEL_PATH}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${TR_CTC_MODEL_PATH}")

    idf_build_get_property(component_targets __COMPONENT_TARGETS)
    if("___idf_espressif__esp-dl" IN_LIST component_targets)
        idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
    elseif("___idf_esp-dl" IN_LIST component_targets)
        idf_component_get_property(espdl_dir esp-dl COMPONENT_DIR)
    endif()

    if(DEFINED espdl_dir AND EXISTS "${espdl_dir}/fbs_loader/cmake/data_file_embed_asm_aligned.cmake")
        set(TR_EMBED_SCRIPT "${espdl_dir}/fbs_loader/cmake/data_file_embed_asm_aligned.cmake")
    else()
        set(TR_EMBED_SCRIPT "${idf_path}/tools/cmake/scripts/data_file_embed_asm.cmake")
    endif()

    set(TR_CTC_EMBED_ASM "${CMAKE_CURRENT_BINARY_DIR}/turkish_ctc.espdl.S")
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            -D "DATA_FILE=${TR_CTC_MODEL_PATH}"
            -D "SOURCE_FILE=${TR_CTC_EMBED_ASM}"
            -D "FILE_TYPE=BINARY"
            -P "${TR_EMBED_SCRIPT}"
        RESULT_VARIABLE TR_EMBED_RES
    )
    if(NOT TR_EMBED_RES EQUAL 0)
        message(FATAL_ERROR "Failed to generate embedded assembly for ${TR_CTC_MODEL_PATH}")
    endif()

    target_sources(${COMPONENT_LIB} PRIVATE "${TR_CTC_EMBED_ASM}")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE HAVE_TR_CTC_MODEL=1)
else()
    message(WARNING "models/turkish_ctc.espdl not found! Run training/prepare_ctc_data.py, train_ctc.py, and export_ctc_espdl.py before flashing.")
endif()
