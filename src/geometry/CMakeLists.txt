add_library(sowilo_geometry STATIC mesh.cpp obj_loader.cpp ply_loader.cpp)
target_link_libraries(sowilo_geometry PUBLIC sowilo_core)
