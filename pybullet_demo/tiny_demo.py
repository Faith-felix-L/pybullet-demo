import pybullet as p
import numpy as np
import cv2
import json
import os
import argparse

def main():
    # 解析命令行参数（--out 指定输出目录，--frames 指定保存帧数）
    parser = argparse.ArgumentParser(description="PyBullet 箱形机器人直线移动演示")
    parser.add_argument("--out", type=str, default="outputs", help="输出文件夹路径")
    parser.add_argument("--frames", type=int, default=8, help="保存的图像帧数（至少5帧）")
    args = parser.parse_args()

    # 创建输出目录（自动创建 outputs 和 outputs/images 文件夹）
    output_dir = args.out
    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)  # 不存在则创建，存在则不报错

    # 1. 启动 PyBullet 仿真（GUI 模式：带可视化窗口，方便观察）
    physicsClient = p.connect(p.GUI)  # 关闭可视化用 p.DIRECT
    p.setGravity(0, 0, -9.8)  # 设置重力（虽然不用动力学，但保持仿真完整）

    # 2. 创建地面（白色，方便观察机器人移动）
    plane_shape = p.createCollisionShape(p.GEOM_PLANE)  # 地面碰撞形状
    p.createMultiBody(
        baseMass=0,  # 地面质量为0（固定不动）
        baseCollisionShapeIndex=plane_shape,
        baseVisualShapeIndex=p.createVisualShape(p.GEOM_PLANE, rgbaColor=[1,1,1,1])
    )

    # 3. 创建箱形机器人（1x1x1米的蓝色立方体）
    box_shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.5, 0.5, 0.5])  # 碰撞形状（半长0.5，总长度1）
    box_visual = p.createVisualShape(
        p.GEOM_BOX, 
        halfExtents=[0.5, 0.5, 0.5], 
        rgbaColor=[0.3, 0.7, 0.9, 1]  # 蓝色（rgba：红、绿、蓝、透明度）
    )
    robot_id = p.createMultiBody(
        baseMass=1,  # 质量（此处不用动力学，但必须设置）
        baseCollisionShapeIndex=box_shape,
        baseVisualShapeIndex=box_visual
    )

    # 4. 预设位置序列：沿 X 轴直线移动（从左到右）
    start_pos = [-4.0, 0.0, 0.5]  # 起点（X=-4，Y=0，Z=0.5：避免贴地）
    end_pos = [4.0, 0.0, 0.5]    # 终点（X=4，Y=0，Z=0.5）
    total_steps = args.frames * 2  # 每2步保存1帧，确保移动均匀
    positions = np.linspace(start=start_pos, stop=end_pos, num=total_steps)  # 生成均匀分布的位置
    orientation = [0, 0, 0, 1]  # 固定朝向（四元数：无旋转，不用改）

    # 5. 初始化日志列表（保存时间戳和位置）
    log_list = []

    # 6. 仿真循环：移动机器人 + 保存图像 + 记录日志
    saved_frame_count = 0  # 已保存的帧数
    for step in range(total_steps):
        # 核心操作：设置机器人当前位置和朝向
        p.resetBasePositionAndOrientation(
            bodyUniqueId=robot_id,  # 机器人ID（创建时返回的编号）
            posObj=positions[step].tolist(),  # 当前位置（numpy数组转列表）
            ornObj=orientation  # 固定朝向
        )

        # 每2步保存1帧（避免帧数过密），且不超过指定帧数
        if step % 2 == 0 and saved_frame_count < args.frames:
         # 假设每步仿真时间为0.02秒（可根据需要调整）
            sim_time = step * 0.02  
            # 获取机器人当前实际位置（验证是否设置成功）
            current_pos, _ = p.getBasePositionAndOrientation(robot_id)

            # 保存图像：设置相机视角
            view_matrix = p.computeViewMatrix(
                cameraEyePosition=[0, -6, 4],  # 相机位置（Y=-6：机器人正后方，Z=4：上方）
                cameraTargetPosition=current_pos,  # 相机对准机器人
                cameraUpVector=[0, 0, 1]  # 相机朝上方向（Z轴）
            )
            projection_matrix = p.computeProjectionMatrixFOV(
                fov=60,  # 视野角度（60度，类似人眼）
                aspect=1.0,  # 图像宽高比（1:1）
                nearVal=0.1,  # 近裁剪面（最近能看到0.1米）
                farVal=50.0   # 远裁剪面（最远能看到50米）
            )

            # 获取相机图像（RGB格式）
            width, height, rgb_img, _, _ = p.getCameraImage(
                width=640, height=480,  # 图像尺寸（640x480像素）
                viewMatrix=view_matrix,
                projectionMatrix=projection_matrix
            )
            # 转换图像格式（PyBullet返回的是RGBA，转成OpenCV支持的BGR）
            # 获取相机图像后，添加类型转换
            rgb_img = np.array(rgb_img, dtype=np.uint8).reshape((height, width, 4))[:, :, :3]
            rgb_img = rgb_img.astype(np.uint8)  # 显式转换为uint8类型
            bgr_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)

            # 保存图像到 outputs/images 文件夹
            img_filename = f"frame_{saved_frame_count:02d}.png"  # 文件名：frame_00.png、frame_01.png...
            img_path = os.path.join(img_dir, img_filename)
            cv2.imwrite(img_path, bgr_img)  # 保存图片

            # 记录日志（时间戳 + 位置，保留4位小数）
            log_entry = {
                "timestamp": round(sim_time, 4),
                "position": [round(x, 4) for x in current_pos]
            }
            log_list.append(log_entry)

            # 打印进度
            print(f"已保存：第 {saved_frame_count} 帧 → 图像路径：{img_path}，位置：{current_pos}")
            saved_frame_count += 1

        # 推进仿真（必须调用，否则时间不更新）
        p.stepSimulation()

    # 7. 保存日志到 logs.json 文件
    log_path = os.path.join(output_dir, "logs.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_list, f, indent=2)  # indent=2：格式化JSON，方便阅读
    print(f"\n日志已保存到：{log_path}")

    # 8. 结束仿真（关闭可视化窗口）
    p.disconnect()
    print("仿真完成！")

if __name__ == "__main__":
    main()