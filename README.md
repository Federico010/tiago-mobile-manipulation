<div align="center">

# L.E.A. — a TIAGo laboratory assistant that listens, plans and acts

<img src="docs/media/hero_grasp.gif" width="640" alt="TIAGo navigates to a table in the simulated laboratory, refines the bottle position, grasps it and lifts it"/>

<sub>Gazebo simulation. Spoken request to fetch the bottle → plan by a vision-language model → navigation to a safe standoff pose → target refinement on the point cloud → grasp and lift. <a href="docs/media/fire_event.mp4"><b>🔊 Fire emergency, with audio</b></a> · <a href="docs/media/grasp_object.mp4">full grasp run</a> · <a href="docs/media/introduction.mp4">self-introduction</a> · <a href="docs/media/safety_question.mp4">safety question</a> · <a href="docs/media/reaction_danger.mp4">unsafe request</a></sub>

<br><br>

**A mobile manipulator for a chemistry lab: it understands spoken requests, knows who is asking,<br>remembers where everything is, and only executes actions that are safe and authorised.**

![ROS 2 Humble](https://img.shields.io/badge/ROS_2-Humble-22314E?logo=ros&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Gazebo](https://img.shields.io/badge/Gazebo-Ignition-F58113)
![Nav2](https://img.shields.io/badge/Nav2-navigation-2E7D32)
![MoveIt](https://img.shields.io/badge/MoveIt_2-manipulation-1E88E5)
![Qwen2.5-VL](https://img.shields.io/badge/Qwen2.5--VL-7B_local-7B1FA2)
![Docker](https://img.shields.io/badge/Docker-GPU-2496ED?logo=docker&logoColor=white)

<sub>Human-Robot Interaction course project (Elective in AI / HRAI), Sapienza University of Rome.</sub>

</div>

---

## Why it matters

In a teaching laboratory, a robot that can hand over glassware, point to the right shelf or explain a safety rule takes some risk away from students and teachers. The hard part is not any single skill but trusting the whole chain: **a language model can produce a plan that sounds right but is unsafe, unauthorised or physically impossible**.

L.E.A. keeps the language model in charge of *understanding* and leaves *execution* to verified robotics modules:

- 🗣️ **Natural interaction.** Speech in (voice activity detection + speech recognition), speech out (Kokoro-82M), plus gestures: waving, pointing, nodding.
- 🧠 **Planning grounded in memory.** A local **Qwen2.5-VL 7B** model reads the request, the camera view and a **3D scene graph** of the lab, and returns a structured JSON plan of high-level actions.
- 🔐 **Role-aware safety.** The robot knows whether a **professor or a student** is talking. Every action in the plan is checked against an action catalogue and the user's permissions before anything moves.
- 🦾 **Verified execution.** Navigation goes through Nav2 to a collision-free approach pose. Grasping refines the object on the live point cloud and only executes candidates that MoveIt validates end to end.
- 🚨 **Events.** A fire, a spill or a gas leak interrupts the current task and switches the robot to a safety response.

<div align="center">
<img src="docs/media/lab_world_top.jpg" width="420" alt="Top view of the simulated laboratory, classroom, storage and bathroom"/>
<img src="docs/media/classroom.jpg" width="420" alt="Classroom with the professor and the TIAGo robot"/><br>
<sub>The Gazebo world built for the project: laboratory, classroom, storage room and bathroom.</sub>
</div>

## How it works

<div align="center">
<img src="docs/media/architecture.png" width="560" alt="Architecture: cameras, LOST-3DSG, graph and SQL database, speech, controller with the vision-language model, action router and robot joints"/>
</div>

```mermaid
flowchart LR
    MIC["Microphone"] --> ASR["VAD + speech<br/>recognition"]
    ASR --> CTRL["Controller"]
    CAM["RGB-D camera"] --> SG["LOST-3DSG<br/>3D scene graph"]
    SG --> DB[("DuckDB<br/>+ graph")]
    CTRL --> DSQL["Text-to-SQL<br/>qwen2.5-coder 3B"] --> DB
    DB --> VLM["Qwen2.5-VL 7B<br/>JSON plan"]
    CTRL --> VLM
    VLM --> AR["Action Router<br/>catalogue + roles"]
    AR --> NAV["Nav2 goal bridge"]
    AR --> GR["Grasp pipeline"]
    AR --> GEST["Gestures, speech"]
    EV["Event node"] -.interrupt.-> AR
```

1. **Perception and memory.** LOST-3DSG segments the RGB-D stream into objects and keeps a persistent, open-vocabulary 3D scene graph (identity, position, size, relations). The graph is stored in DuckDB, and a small text-to-SQL model retrieves the part of the graph relevant to each request.
2. **Planning.** Qwen2.5-VL receives the request, the user's role, the camera image and the retrieved graph, and answers with a JSON plan of actions from a fixed catalogue: *navigate, grasp, release, point, wave, speak, observe, rest*, and others.
3. **Validation and execution.** The Action Router checks each action against the catalogue and the role permissions, then runs the actions one by one, waiting for each module's success before moving on.

### A complete run: a fire during a task

<div align="center">

https://github.com/Federico010/tiago-mobile-manipulation/raw/main/docs/media/fire_event.mp4

<sub>🔊 Turn the sound on. The professor asks TIAGo to go to the storage room. Halfway there the event node raises a fire in the lab: the current plan is stopped, the emergency is injected into the conversation, the VLM replans and the robot heads to the people in the lab to speak to them. (Edited: navigation parts sped up.)</sub>

</div>

<div align="center">
<img src="docs/media/vlm_plan.png" width="720" alt="Terminal: the VLM returns a JSON plan with present_yourself and wave actions, and the Action Router accepts and runs it"/><br>
<sub>What the planner returns: a JSON plan of catalogue actions (here <i>present_yourself</i> and <i>wave</i>, with the text to speak), accepted and executed by the Action Router.</sub>
</div>

<table>
<tr>
<td width="33%"><img src="docs/media/depth_view.jpg" alt="Depth image of the lab"/></td>
<td width="33%"><img src="docs/media/object_detection.jpg" alt="Open-vocabulary detections: monitor, desk, chair, student"/></td>
<td width="33%"><img src="docs/media/rviz_semantic_markers.jpg" alt="Segmented objects as markers in RViz"/></td>
</tr>
<tr>
<td><sub>Depth from the robot's head camera</sub></td>
<td><sub>Open-vocabulary detection of objects and people</sub></td>
<td><sub>Objects in the 3D scene graph, shown as markers in RViz</sub></td>
</tr>
</table>

### Navigation: a safe place to stand

The scene graph gives the **centre** of the target, but the robot cannot drive into a desk or a person. The Nav2 goal bridge therefore generates four candidate approach poses at a 0.50 m standoff around the target, all facing it. It rejects any candidate that is off the map, unknown, or too close to an obstacle in the global costmap, then picks the one with the lowest score

> *S = d<sub>travel</sub> + 0.75 (1 − a) + 0.02 c<sub>obs</sub>*

which balances distance to travel, alignment *a* with the side already facing the robot, and the costmap value *c<sub>obs</sub>* around the pose.

<table>
<tr>
<td width="50%"><img src="docs/media/navigation_map.gif" alt="RViz: the SLAM map of the building with the Nav2 path; after the fire event the path is replanned toward the lab"/></td>
<td width="50%"><img src="docs/media/approach_professor.gif" alt="TIAGo approaches the professor in the classroom and stops facing him"/></td>
</tr>
<tr>
<td><sub>The SLAM map built with SLAM Toolbox and the Nav2 path (8×). When the fire event arrives, the goal changes and the path is replanned toward the lab.</sub></td>
<td><sub>"Go to the professor": the person is found in the scene graph and the robot stops at a safe standoff, facing him (4×).</sub></td>
</tr>
</table>

### Grasping: from a semantic prior to a validated grasp

The object's size in the scene graph is good enough to find it, but not to grasp it. Once TIAGo is in front of the object:

1. **Target refiner.** The head tilts down, and the live point cloud around the prior is clustered into horizontal cells and connected components. The component that best matches the expected position and size gives the new centre and bounding box, and a **median over several point-cloud samples** removes depth outliers.
2. **Geometric grasp planner.** The object is classified as *thin upright*, *upright* or *generic*. A finite set of side and top candidates follows, each with an approach axis, closing axis, required opening, pregrasp, grasp and lift pose and a score. Candidates wider than the gripper (9 cm) are discarded.
3. **Pickability check with MoveIt.** The table and the object are added to the planning scene. Each candidate is tested as one continuous sequence, **initial motion → pregrasp → grasp → lift**, and the first fully feasible one is executed, with the gripper closing until contact.

## Results

The trials ran in the Gazebo laboratory and were evaluated qualitatively through representative runs:

- **Fetching a bottle** (navigate → refine → grasp → lift → home) completed successfully in most trials. The navigation bridge stopped at a collision-free standoff of about 0.50–0.60 m.
- **Role awareness.** Requests from a professor could trigger navigation and manipulation. The same physical requests from a student received information only, even when the language model had put a physical action in its plan.
- **Safety events.** A simulated fire interrupted the current task. The robot then searched for people and told them to leave, which worked in most trials.
- **Unsafe or ambiguous requests.** The robot answers with guidance instead of acting (for example when asked about mixing chemicals), asks for clarification, or reports a controlled failure rather than guessing a target.
- **Social behaviour.** Self-introduction with a wave, safety explanations, and directions to rooms using the scene graph.

<div align="center">
<img src="docs/media/wave.gif" width="320" alt="TIAGo raises its arm and waves while introducing itself"/><br>
<sub>Waving during the self-introduction (<a href="docs/media/introduction.mp4">video with audio</a>).</sub>
</div>

<div align="center">
<img src="docs/media/semantic_graph.png" width="420" alt="3D scene graph of the laboratory with object nodes and relations"/><br>
<sub>Part of the 3D scene graph built by the robot: objects (nodes) and spatial relations (edges).</sub>
</div>

## My contribution

The three of us built L.E.A. together and worked across the whole system, so the parts below are shared rather than split by person. I contributed throughout the stack:

- **language and vision-language models**: the VLM planner and its prompts, the structured JSON plans, LLM-based text-to-SQL and the vision-language-action loop that turns a request into robot actions;
- **speech and audio**: voice activity detection, speech recognition, speech synthesis and the spoken dialogue with the robot;
- **semantic memory**: the 3D scene graph and its database;
- **navigation**: costmap-checked approach poses and Nav2 integration;
- **grasping**: point-cloud target refinement, geometric grasp candidates and MoveIt execution;
- **execution logic**: the Action Router with role checks and the emergency events;
- **simulation**: the Gazebo laboratory and the integration of everything in Docker.

## Repository layout

```
exchange/src/tiago/          our ROS 2 package
  nodes/action_router.py       validates and executes the JSON plan
  nodes/nav2_goal_bridge.py    semantic target -> safe approach pose -> Nav2
  nodes/grasp_bridge.py        grasp action -> refiner -> grasp node
  nodes/target_refiner.py      point-cloud refinement of the object
  nodes/grasp_object.py        candidates, MoveIt pickability, execution
  nodes/utils/grasp_geometry.py  geometric grasp planner
  nodes/{vlm,controller,dsql,graph,asr,speakers,event_node}.py ...
  config/ launch/ worlds/ maps/ msg/
patches/lost-3dsg.patch      our changes to LOST-3DSG (camera transform, models, prompts)
scripts/get_lost3dsg.sh      fetches LOST-3DSG upstream and applies the patch
dockerfiles/                 GPU image (ROS 2, TIAGo simulation, Ollama models), requirements.txt
start_tiago.sh               starts the simulation container (GPU); start_tiago_cpu.sh for CPU
```

## Run it

Requirements: Docker with NVIDIA GPU support, an X11 or XWayland display, and about 12 GB of VRAM for the local models.

```bash
git clone https://github.com/Federico010/tiago-mobile-manipulation.git && cd tiago-mobile-manipulation
./scripts/get_lost3dsg.sh                      # LOST-3DSG upstream + our patch
cd dockerfiles && ./download_weights.sh && docker build -t tiago:latest . && cd ..
export HF_TOKEN=<your Hugging Face token>      # optional, only for gated models
bash start_tiago.sh
```

Then, inside the container: `slam_mapping.launch.py` to map, `navigation.launch.py` to navigate, the LOST-3DSG `perception` and `object_manager` nodes to build the scene graph, and `action.launch.py` plus the `microphone`, `speakers` and `llm_chat` nodes to talk to the robot. The full sequence is in [`exchange/README.md`](exchange/README.md). Python dependencies are listed in [`dockerfiles/requirements.txt`](dockerfiles/requirements.txt).

## Credits

**Federico Urbini**, Daniele Petrini and Andrea Pizzi, Sapienza University of Rome.

Built on [LOST-3DSG](https://github.com/Lab-RoCoCo-Sapienza/lost-3dsg) (Lab RoCoCo, Sapienza), fetched from upstream and patched for TIAGo. It also uses the [PAL TIAGo](https://github.com/pal-robotics) simulation, Nav2, MoveIt 2, Qwen2.5-VL and Qwen2.5-Coder through Ollama, Silero VAD and Kokoro-82M.

> This is a curated public copy of the course repository, rebuilt as a readable history. Third-party code and papers are referenced rather than copied, and credentials were removed from the launch scripts.
