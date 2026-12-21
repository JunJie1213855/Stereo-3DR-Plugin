import argparse, json, os, signal, subprocess, time
from pathlib import Path
import numpy as np
import yaml
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--required',action='store_true')
parser.add_argument('--viewer-check',action='store_true')
parser.add_argument('--type',default='point_cloud')
parser.add_argument('--mode',default='rectified_uv_depth')
args=parser.parse_args()
os.environ['ROS_DOMAIN_ID']='89'
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image,PointCloud,PointCloud2,PointField,ChannelFloat32
from geometry_msgs.msg import Point32
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from visualization_msgs.msg import Marker
from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
from std_srvs.srv import Trigger
root=args.output.resolve();root.mkdir(parents=True,exist_ok=True)
label=args.type+'_'+args.mode
out=root/label;out.mkdir(exist_ok=True)
from ament_index_python.packages import get_package_share_directory
config=yaml.safe_load((Path(get_package_share_directory('stereo_recon'))/'config/euroc.yaml').read_text())
p=config['stereo_reconstruction']['ros__parameters']
p['use_sim_time']=False
p['input'].update(pose_topic='/test/pose',feature_topic='/test/features',pose_child_frame='imu',
                  pose_reference='imu',pose_wait_sec=1.0)
p['frames']['world']='map'
p['stereo']['sgbm'].update(num_disparities=64,speckle_window_size=0)
p['features'].update(enabled=True,message_type=args.type,mode=args.mode,
                     frame_id='map' if args.mode=='world_points' else p['frames']['left_rectified'],
                     radius=0,strength=1.0,wait_sec=.1,required=args.required)
p['tsdf'].update(keyframe_translation=100.,keyframe_rotation_deg=180.)
p['output'].update(export_cloud=True,cloud_voxel_size=0.,cloud_path=str(out/'world.ply'),
                    publish_clouds=False,map_path=str(out/'surface.ply'),publish_mesh=True,
                    mesh_publish_period_sec=.1,mesh_path=str(out/'mesh.ply'))
for side in ['left','right']:
 p['camera'][side].update(model='pinhole',distortion_model='radtan',resolution=[320,160],
        intrinsics=[200.,200.,160.,80.],distortion_coeffs=[0.,0.,0.,0.])
imu_from_left=np.array([[0.,-1.,0.,.2],[1.,0.,0.,-.1],[0.,0.,1.,.05],[0.,0.,0.,1.]])
right_from_left=np.eye(4);right_from_left[0,3]=-.1
p['extrinsics']['T_imu_left']=imu_from_left.reshape(-1).tolist()
p['extrinsics']['T_right_left']=right_from_left.reshape(-1).tolist()
p['texture']={'enabled':True,'max_keyframes':4,'min_view_cosine':.3,
              'depth_tolerance':.05,'relative_depth_tolerance':.01,
              'image_border':2,'publish_period_sec':.1,
              'directory':str(out/'texture_exports'),'keep_live_snapshots':2}
parameters=out/'config.yaml';parameters.write_text(yaml.safe_dump(config))
log=(out/'node.log').open('w')
process=subprocess.Popen(['ros2','launch','stereo_recon','stereo_recon.launch.py',
            'config_file:='+str(parameters),'rviz:=false'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
rclpy.init();node=rclpy.create_node('check_stereo_feature_constraints')
depths={};disparities={};statuses=[];meshes=[];texture_updates=[]
def image_callback(store):
 def receive(m):store[m.header.stamp.sec]=np.frombuffer(m.data,np.float32).reshape(m.height,m.width).copy()
 return receive
mesh_qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
subscriptions=[node.create_subscription(String,'/stereo/textured_mesh',lambda m:texture_updates.append(m.data),mesh_qos),node.create_subscription(Marker,'/stereo/mesh',lambda m:meshes.append(m),mesh_qos),node.create_subscription(Image,'/stereo/depth',image_callback(depths),qos_profile_sensor_data),
 node.create_subscription(Image,'/stereo/disparity',image_callback(disparities),qos_profile_sensor_data),
 node.create_subscription(String,'/stereo/status',lambda m:statuses.append(m.data),10)]
left=node.create_publisher(Image,'/cam0/image_raw',qos_profile_sensor_data)
right=node.create_publisher(Image,'/cam1/image_raw',qos_profile_sensor_data)
odom=node.create_publisher(Odometry,'/test/pose',qos_profile_sensor_data)
feature=node.create_publisher(PointCloud if args.type=='point_cloud' else PointCloud2,'/test/features',qos_profile_sensor_data)
def until(predicate,seconds=15):
 end=time.monotonic()+seconds
 while not predicate():
  if process.poll() is not None:raise RuntimeError('node exited '+str(process.returncode))
  if time.monotonic()>end:raise TimeoutError('ROS wait')
  rclpy.spin_once(node,timeout_sec=.02)
def spin(seconds):
 end=time.monotonic()+seconds
 while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.01)
rng=np.random.default_rng(42);image=rng.integers(0,256,(160,320),np.uint8)
shifted=np.zeros_like(image);shifted[:,:-8]=image[:,8:]
world_from_imu=np.eye(4);angle=.2
world_from_imu[:3,:3]=[[np.cos(angle),-np.sin(angle),0],[np.sin(angle),np.cos(angle),0],[0,0,1]]
world_from_imu[:3,3]=[1,2,3]
world_from_camera=world_from_imu@imu_from_left
u,v,target=150.,80.,9.
camera_point=np.array([(u-160.)*(20/target)/200.,0.,20/target,1.])
world_point=(world_from_camera@camera_point)[:3]
def send_features(stamp,bad_frame=False):
 frame=p['features']['frame_id']
 if args.type=='point_cloud':
  m=PointCloud();m.header.stamp.sec=stamp;m.header.frame_id='wrong' if bad_frame else frame
  m.points=[Point32(x=float(world_point[0]),y=float(world_point[1]),z=float(world_point[2]))]
  for name,value in [('u',u),('v',v),('depth',20/target),('confidence',1.)]:
   ch=ChannelFloat32();ch.name=name;ch.values=[float(value)];m.channels.append(ch)
 else:
  import struct
  m=PointCloud2();m.header.stamp.sec=stamp;m.header.frame_id='wrong' if bad_frame else frame
  m.height=1;m.width=1;m.point_step=28;m.row_step=28;m.is_dense=True
  names=['x','y','z','u','v','depth','confidence']
  m.fields=[PointField(name=n,offset=i*4,datatype=PointField.FLOAT32,count=1) for i,n in enumerate(names)]
  m.data=struct.pack('<7f',*world_point,u,v,20/target,1.)
 feature.publish(m)
def send_frame(stamp,feature_stamp=None,bad_frame=False,expect_depth=True):
 pose=Odometry();pose.header.stamp.sec=stamp;pose.header.frame_id='map';pose.child_frame_id='imu'
 pose.pose.pose.orientation.w=float(np.cos(angle/2));pose.pose.pose.orientation.z=float(np.sin(angle/2))
 pose.pose.pose.position.x=1.;pose.pose.pose.position.y=2.;pose.pose.pose.position.z=3.
 odom.publish(pose)
 if feature_stamp is not None:send_features(feature_stamp,bad_frame)
 spin(.08)
 for pub,data in [(left,image),(right,shifted)]:
  m=Image();m.header.stamp.sec=stamp;m.height=160;m.width=320;m.encoding='mono8';m.step=320;m.data=data.tobytes();pub.publish(m)
 if expect_depth:until(lambda:stamp in depths and stamp in disparities)
 else:
  spin(.4)
  assert stamp not in depths and stamp not in disparities
def call(name):
 client=node.create_client(Trigger,name);assert client.wait_for_service(timeout_sec=5)
 future=client.call_async(Trigger.Request());until(future.done)
 response=future.result();assert response.success,response.message
 node.destroy_client(client);return response.message
viewer_process=None
viewer_log=None
try:
 if args.viewer_check:
  viewer_log=(out/'viewer.log').open('w')
  viewer_script=Path(get_package_share_directory('stereo_recon'))/'scripts/TexturedMeshViewer.py'
  viewer_process=subprocess.Popen(['python3',str(viewer_script),'--headless',
      '--screenshot',str(out/'viewer.png'),'--exit-after-updates','1','--timeout','45'],
      stdout=viewer_log,stderr=subprocess.STDOUT,start_new_session=True)
 until(lambda:all(pub.get_subscription_count()>0 for pub in [left,right,odom,feature]))
 spin(1.0)
 send_frame(101,101)
 assert abs(float(disparities[101][80,150])-9.)<1e-4,disparities[101][80,150]
 assert abs(float(depths[101][80,150])-20/9)<1e-5
 send_frame(102,expect_depth=not args.required) # Optional missing features must not block reconstruction.
 if not args.required:assert abs(float(disparities[102][80,150])-8.)<.2
 send_frame(103,101,expect_depth=not args.required) # Stale observation must not be reused.
 if not args.required:assert abs(float(disparities[103][80,150])-8.)<.2
 send_frame(104,104,True,expect_depth=not args.required) # Wrong frame must not constrain depth.
 if not args.required:assert abs(float(disparities[104][80,150])-8.)<.2
 save=call('/stereo/save_raw_cloud');call('/stereo/save_map')
 mesh_save=call('/stereo/save_mesh')
 texture_save=call('/stereo/save_textured_mesh')
 until(lambda:any(path for path in texture_updates))
 live_manifest=Path(next(path for path in reversed(texture_updates) if path))
 scene=json.loads(live_manifest.read_text())
 assert scene['textured_triangles']>100 and scene['textured_triangles']<=scene['triangles']
 import subprocess
 viewer_script=Path(get_package_share_directory('stereo_recon'))/'scripts/TexturedMeshViewer.py'
 validation=subprocess.run(['python3',str(viewer_script),'--manifest',str(live_manifest),'--validate-only'],
                           capture_output=True,text=True,timeout=30)
 assert validation.returncode==0,validation.stdout+validation.stderr
 texture_late=[]
 texture_late_sub=node.create_subscription(String,'/stereo/textured_mesh',lambda m:texture_late.append(m.data),mesh_qos)
 until(lambda:bool(texture_late))
 assert texture_late[-1]
 node.destroy_subscription(texture_late_sub)

 until(lambda:any(m.action==Marker.ADD and len(m.points)>300 for m in meshes))
 marker=next(m for m in reversed(meshes) if m.action==Marker.ADD)
 assert marker.header.frame_id=='map' and marker.type==Marker.TRIANGLE_LIST
 assert len(marker.points)%3==0 and len(marker.colors)==len(marker.points)
 late=[]
 late_sub=node.create_subscription(Marker,'/stereo/mesh',lambda m:late.append(m),mesh_qos)
 until(lambda:bool(late))
 assert late[-1].action==Marker.ADD and len(late[-1].points)==len(marker.points)
 node.destroy_subscription(late_sub)
 lines=(out/'mesh.ply').read_text().splitlines()
 nv=int(next(l.split()[-1] for l in lines if l.startswith('element vertex ')))
 nf=int(next(l.split()[-1] for l in lines if l.startswith('element face ')))
 start=lines.index('end_header')+1
 vertices=np.array([[float(v) for v in l.split()[:3]] for l in lines[start:start+nv]])
 faces=np.array([[int(v) for v in l.split()[1:]] for l in lines[start+nv:]],dtype=np.int64)
 assert len(faces)==nf and nf>100 and faces.min()>=0 and faces.max()<nv
 assert np.isfinite(vertices).all()
 normal=np.cross(vertices[faces[:,1]]-vertices[faces[:,0]],vertices[faces[:,2]]-vertices[faces[:,0]])
 assert (np.linalg.norm(normal,axis=1)>1e-12).all()

 with (out/'world.ply').open('rb') as f:
  count=0
  while True:
   line=f.readline()
   if line.startswith(b'element vertex '):count=int(line.split()[-1])
   if line==b'end_header\n':break
  records=np.frombuffer(f.read(),dtype=[('xyz','<f4',(3,)),('rgb','u1',(3,))])
 assert count==len(records)
 offset=0
 for stamp in ([101] if args.required else [101,102,103,104]):
  d=depths[stamp];y,x=np.where(np.isfinite(d)&(d>0));z=d[y,x].astype(np.float64)
  camera=np.column_stack(((x-160)*z/200,(y-80)*z/200,z))
  expected=camera@world_from_camera[:3,:3].T+world_from_camera[:3,3]
  np.testing.assert_allclose(records['xyz'][offset:offset+len(z)],expected,atol=1e-6,rtol=1e-6)
  offset+=len(z)
 assert offset==count
 assert any('features_accepted=1' in s and 'corrected=1' in s for s in statuses),statuses
 call('/stereo/clear_map')
 until(lambda:meshes and meshes[-1].action==Marker.DELETE)
 until(lambda:texture_updates and texture_updates[-1]=='')
 spin(.2)
 assert meshes[-1].action==Marker.DELETE
 send_frame(105,105)
 until(lambda:meshes[-1].action==Marker.ADD)
 until(lambda:texture_updates[-1]!='')
 assert abs(float(disparities[105][80,150])-9.)<1e-4
 report={'success':True,'type':args.type,'mode':args.mode,'guided_disparity':float(disparities[101][80,150]),
         'guided_depth':float(depths[101][80,150]),'required':args.required,'missing_stale_wrong_frame_policy_verified':True,
         'imu_pose_and_nontrivial_camera_extrinsic_verified':True,'saved_points':count,
         'clear_and_new_constraints':True,'mesh_triangles':nf,'mesh_vertices':nv,
         'mesh_marker_late_join_and_clear_verified':True,'textured_triangles':scene['textured_triangles'],
         'texture_manifest_late_join_and_clear_verified':True,'texture_save_message':texture_save,
         'open3d_load_verified':True,'mesh_save_message':mesh_save,'save_message':save}
 if viewer_process is not None:
  viewer_process.wait(timeout=45)
  assert viewer_process.returncode==0,(out/'viewer.log').read_text()
  assert (out/'viewer.png').exists()
  report['open3d_ros_subscription_and_render_verified']=True
 (out/'results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
finally:
 if viewer_process is not None and viewer_process.poll() is None:
  os.killpg(viewer_process.pid,signal.SIGTERM)
  viewer_process.wait(timeout=10)
 if viewer_log is not None:viewer_log.close()
 node.destroy_node();rclpy.shutdown()
 if process.poll() is None:
  os.killpg(process.pid,signal.SIGINT)
  try:process.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
 log.close()
