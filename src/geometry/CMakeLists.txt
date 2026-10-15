add_library(sowilo_geometry STATIC mesh.cpp)
target_link_libraries(sowilo_geometry PUBLIC sowilo_mesh_data)
