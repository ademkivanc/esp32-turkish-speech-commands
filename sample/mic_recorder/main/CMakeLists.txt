idf_build_get_property(idf_path IDF_PATH)
if(EXISTS "${idf_path}/components/esp_driver_uart")
    set(REC_UART_REQ esp_driver_uart)
else()
    set(REC_UART_REQ driver)
endif()

idf_component_register(
    SRCS "main.cpp"
    INCLUDE_DIRS "."
    PRIV_INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}/../../../components/esp_tr_vr/src"
    REQUIRES esp_tr_vr ${REC_UART_REQ}
)
