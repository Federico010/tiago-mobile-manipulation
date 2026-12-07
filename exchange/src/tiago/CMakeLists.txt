cmake_minimum_required(VERSION 3.8)
project(tiago)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(sensor_msgs REQUIRED)

# ===========================================================================
# 1. Personalised ROS2 messages
# ===========================================================================
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/VLMRequest.msg"
  "msg/GraspTarget.msg"
  DEPENDENCIES sensor_msgs
)

# ===========================================================================
# 2. Python scripts
# ===========================================================================
set(SCRIPTS_DIR "nodes")

install(
  DIRECTORY "${SCRIPTS_DIR}/utils"
  DESTINATION lib/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
)

install(PROGRAMS ${SCRIPTS_DIR}/action_router.py DESTINATION lib/${PROJECT_NAME} RENAME action_router)
install(PROGRAMS ${SCRIPTS_DIR}/asr.py DESTINATION lib/${PROJECT_NAME} RENAME automatic_speak_detection)
install(PROGRAMS ${SCRIPTS_DIR}/base_scan_filter.py DESTINATION lib/${PROJECT_NAME} RENAME tiago_base_scan_filter)
install(PROGRAMS ${SCRIPTS_DIR}/controller.py DESTINATION lib/${PROJECT_NAME} RENAME controller)
install(PROGRAMS ${SCRIPTS_DIR}/depth.py DESTINATION lib/${PROJECT_NAME} RENAME depth_cleaner)
install(PROGRAMS ${SCRIPTS_DIR}/dsql.py DESTINATION lib/${PROJECT_NAME} RENAME dsql)
install(PROGRAMS ${SCRIPTS_DIR}/event_node.py DESTINATION lib/${PROJECT_NAME} RENAME event_node)
install(PROGRAMS ${SCRIPTS_DIR}/graph.py DESTINATION lib/${PROJECT_NAME} RENAME graph)
install(PROGRAMS ${SCRIPTS_DIR}/grasp_bridge.py DESTINATION lib/${PROJECT_NAME} RENAME grasp_bridge)
install(PROGRAMS ${SCRIPTS_DIR}/grasp_object.py DESTINATION lib/${PROJECT_NAME} RENAME grasp_object)
install(PROGRAMS ${SCRIPTS_DIR}/llm_chat.py DESTINATION lib/${PROJECT_NAME} RENAME llm_chat)
install(PROGRAMS ${SCRIPTS_DIR}/microphone.py DESTINATION lib/${PROJECT_NAME} RENAME microphone)
install(PROGRAMS ${SCRIPTS_DIR}/nav2_goal_bridge.py DESTINATION lib/${PROJECT_NAME} RENAME nav2_goal_bridge)
install(PROGRAMS ${SCRIPTS_DIR}/speakers.py DESTINATION lib/${PROJECT_NAME} RENAME speakers)
install(PROGRAMS ${SCRIPTS_DIR}/target_refiner.py DESTINATION lib/${PROJECT_NAME} RENAME target_refiner)
install(PROGRAMS ${SCRIPTS_DIR}/teleop.py DESTINATION lib/${PROJECT_NAME} RENAME teleop)
install(PROGRAMS ${SCRIPTS_DIR}/vlm_format.py DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS ${SCRIPTS_DIR}/vlm.py DESTINATION lib/${PROJECT_NAME} RENAME vlm)

# ===========================================================================
# 3. Package resources
# ===========================================================================
function(install_share_directory directory_name)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${directory_name}")
    install(
      DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/${directory_name}/"
      DESTINATION "share/${PROJECT_NAME}/${directory_name}"
    )
  endif()
endfunction()

install_share_directory(launch)
install_share_directory(worlds)
install_share_directory(maps)
install_share_directory(config)
install_share_directory(models)
install_share_directory(rviz)
install_share_directory(urdf)

# Resource index for Gazebo worlds
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/worlds")
  install(
    DIRECTORY worlds/
    DESTINATION share/pal_gazebo_worlds_private/worlds
  )
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/resource/pal_gazebo_worlds_private")
  install(
    FILES resource/pal_gazebo_worlds_private
    DESTINATION share/ament_index/resource_index/packages
  )
endif()

ament_export_dependencies(rosidl_default_runtime)
ament_package()