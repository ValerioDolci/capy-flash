# The LoRA adapters of the families that take --lora: the file joins the loading library, its upload
# the runtime library.
target_sources(ninfer_model_loading PRIVATE "${CMAKE_CURRENT_LIST_DIR}/lora.cpp")
target_sources(ninfer_model_runtime PRIVATE "${CMAKE_CURRENT_LIST_DIR}/parameters.cpp")
