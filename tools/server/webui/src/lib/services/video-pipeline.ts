import { getJsonHeaders } from '$lib/utils';

export interface VideoPipelineShot {
  id?: string;
  start_seconds: number;
  end_seconds: number;
  prompt: string;
  negative_prompt?: string;
  continuity?: { subject?: string; lighting?: string; location?: string };
  checkpoint_count: number;
}
export interface VideoPipelineCheckpoint {
  id: string;
  shot_index: number;
  time_seconds: number;
  prompt: string;
  negative_prompt?: string;
  status: 'pending' | 'generating' | 'ready' | 'failed';
  approval: 'pending' | 'approved';
  artifact_url?: string;
  /** Cached small JPEG of the still; the full image loads only when opened. */
  thumbnail_url?: string;
  reference_labels?: string[];
  reference_count?: number;
}
export interface VideoPipelineSegment {
  id: string;
  checkpoint_id: string;
  start_seconds?: number;
  end_seconds?: number;
  status: string;
  artifact_url?: string;
  /** Cached JPEG frame of the clip; the mp4 loads only when played. */
  thumbnail_url?: string;
  reference_labels?: string[];
  reference_count?: number;
}
export interface VideoPipeline {
  id: string;
  revision: number;
  description: string;
  status: string;
  duration_seconds: number;
  fps: number;
  // WHICH MODELS THIS PIPELINE RUNS ON. Pinned per pipeline so a long-lived
  // document keeps its planner, checkpoint model and render model even as the
  // server's defaults change underneath it.
  chat_model?: string;
  model?: string;
  image_lora?: string;
  video_model?: string;
  video_lora?: string;
  // Render-quality knobs pinned per pipeline. cfg_scale 0 keeps the model's
  // single-branch default; steps 0 keeps the checkpoint's own schedule; seed
  // -1 lets the render pick a stable per-pipeline base. negative_prompt and
  // video_size, when set, apply to every segment of this pipeline.
  cfg_scale?: number;
  steps?: number;
  seed?: number;
  negative_prompt?: string;
  video_size?: string;
  shots: VideoPipelineShot[];
  checkpoints: VideoPipelineCheckpoint[];
  segments: VideoPipelineSegment[];
  references?: { id: string; label: string; url: string; thumbnail_url?: string }[];
  full_video?: { id?: string; artifact_id?: string; url?: string; segments?: number; thumbnail_url?: string };
  progress?: { stage: string; completed: number; total: number; active_checkpoint_id?: string; current_step?: number; total_steps?: number; fraction?: number; phase?: string };
  workflow_id?: string;
  workflow_backend?: 'semanta' | 'local';
  error?: string;
  // The planner conversation, persisted with the pipeline so a revision after
  // navigating away or restarting the server still has its context.
  plan_messages?: { role: string; content: string }[];
}
export interface VideoPipelineSettings {
  chat_model?: string;
  model?: string;
  image_lora?: string;
  video_model?: string;
  video_lora?: string;
  cfg_scale?: number;
  steps?: number;
  seed?: number;
  negative_prompt?: string;
  video_size?: string;
}
async function request(path:string, init?:RequestInit) { const r=await fetch(path,{...init,headers:{...getJsonHeaders(),...(init?.headers||{})}}); if(!r.ok){const e=await r.json().catch(()=>({})); throw new Error(e?.error?.message||'Pipeline request failed');} return r.json(); }
export class VideoPipelineService {
  static list(limit=20):Promise<{data: VideoPipeline[]}>{return request('/v1/video-pipelines?limit='+encodeURIComponent(String(limit)));}
  static create(input:Record<string,unknown>):Promise<VideoPipeline>{return request('/v1/video-pipelines',{method:'POST',body:JSON.stringify(input)});}
  static plan(id:string,shots:VideoPipelineShot[]):Promise<VideoPipeline>{return request('/v1/video-pipelines/'+encodeURIComponent(id)+'/plan',{method:'POST',body:JSON.stringify({shots})});}
  static generatePlan(id:string,opts:{model?:string;temperature?:number}={}):Promise<VideoPipeline>{return request('/v1/video-pipelines/'+encodeURIComponent(id)+'/plan/generate',{method:'POST',body:JSON.stringify(opts)});}
  static revisePlan(id:string,message:string,opts:{model?:string;temperature?:number}={}):Promise<VideoPipeline>{return request('/v1/video-pipelines/'+encodeURIComponent(id)+'/plan/revise',{method:'POST',body:JSON.stringify({message,...opts})});}
  static settings(id:string,settings:VideoPipelineSettings):Promise<{pipeline:VideoPipeline;checkpoints_reset:number}>{return request('/v1/video-pipelines/'+encodeURIComponent(id)+'/settings',{method:'POST',body:JSON.stringify(settings)});}
  static generateCheckpoints(id:string):Promise<VideoPipeline>{return request('/v1/video-pipelines/'+encodeURIComponent(id)+'/checkpoints/generate',{method:'POST',body:'{}'});}
  static regenerateCheckpoint(id:string, checkpointId:string):Promise<VideoPipeline>{return request('/v1/video-pipelines/'+encodeURIComponent(id)+'/checkpoints/'+encodeURIComponent(checkpointId)+'/regenerate',{method:'POST',body:'{}'});}
  static deleteCheckpoint(id:string, checkpointId:string):Promise<VideoPipeline>{return request('/v1/video-pipelines/'+encodeURIComponent(id)+'/checkpoints/'+encodeURIComponent(checkpointId),{method:'DELETE'});}
  static deleteAllCheckpoints(id:string):Promise<VideoPipeline>{return request('/v1/video-pipelines/'+encodeURIComponent(id)+'/checkpoints',{method:'DELETE'});}
  static approve(id:string, checkpointId:string):Promise<VideoPipeline>{return request('/v1/video-pipelines/'+encodeURIComponent(id)+'/checkpoints/'+encodeURIComponent(checkpointId)+'/approve',{method:'POST',body:'{}'});}
  static render(id:string):Promise<VideoPipeline>{return request('/v1/video-pipelines/'+encodeURIComponent(id)+'/render',{method:'POST',body:'{}'});}
  static get(id:string):Promise<VideoPipeline>{return request('/v1/video-pipelines/'+encodeURIComponent(id));}
  static remove(id:string):Promise<{id:string;deleted:boolean;artifacts_deleted:number}>{return request('/v1/video-pipelines/'+encodeURIComponent(id),{method:'DELETE'});}
  static cancel(id:string):Promise<VideoPipeline>{return request('/v1/video-pipelines/'+encodeURIComponent(id)+'/cancel',{method:'POST',body:'{}'});}
  static events(id:string,onEvent:(event:any)=>void):EventSource { const es=new EventSource('/v1/video-pipelines/'+encodeURIComponent(id)+'/events'); es.onmessage=e=>{if(e.data==='[DONE]'){es.close();return;} try{onEvent(JSON.parse(e.data));}catch{}}; return es; }
}
