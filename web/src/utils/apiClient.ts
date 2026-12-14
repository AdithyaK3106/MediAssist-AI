import {
  ChannelId,
  Message,
  SpecialistReferralCard,
  VitalsSummaryItem,
  RecommendedHospital
} from '@/types/chat';

export interface ChatApiResponse {
  status: string;
  channel_id: string;
  message: string;
  is_emergency?: boolean;
  referral_card?: SpecialistReferralCard | null;
  vitals_summary?: VitalsSummaryItem[] | null;
  recommended_hospitals?: RecommendedHospital[] | null;
  citation?: string | null;
  quick_replies?: string[] | null;
  source?: 'fastapi_backend' | 'local_clinical_engine';
  profile?: any;
  decision?: any;
}

export async function sendChatMessage({
  channelId,
  message,
  sessionId = 'default_patient',
  latitude = 12.9716,
  longitude = 77.5946,
  demographics,
  language = 'en'
}: {
  channelId: ChannelId;
  message: string;
  sessionId?: string;
  latitude?: number;
  longitude?: number;
  demographics?: Record<string, any>;
  language?: 'en' | 'hi';
}): Promise<ChatApiResponse> {
  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      message,
      channel_id: channelId,
      session_id: sessionId,
      latitude,
      longitude,
      demographics,
      language
    }),
  });

  if (!res.ok) {
    throw new Error(`Failed to send message: ${res.statusText}`);
  }

  return await res.json();
}



export async function uploadLabReport({
  file,
  reportText,
  sessionId = 'default_patient',
  latitude = 12.9716,
  longitude = 77.5946
}: {
  file?: File | Blob;
  reportText?: string;
  sessionId?: string;
  latitude?: number;
  longitude?: number;
}): Promise<ChatApiResponse> {
  const formData = new FormData();
  if (file) {
    formData.append('file', file);
  }
  if (reportText) {
    formData.append('report_text', reportText);
  }
  formData.append('session_id', sessionId);
  formData.append('latitude', latitude.toString());
  formData.append('longitude', longitude.toString());

  const res = await fetch('/api/labs/analyze', {
    method: 'POST',
    body: formData,
  });

  if (!res.ok) {
    throw new Error(`Failed to analyze lab report: ${res.statusText}`);
  }

  return await res.json();
}

export async function streamChatMessage({
  channelId,
  message,
  sessionId = 'default_patient',
  latitude = 12.9716,
  longitude = 77.5946,
  demographics,
  language = 'en',
  onToken,
  onMeta,
  onComplete,
  onError
}: {
  channelId: ChannelId;
  message: string;
  sessionId?: string;
  latitude?: number;
  longitude?: number;
  demographics?: Record<string, any>;
  language?: 'en' | 'hi';
  onToken: (token: string) => void;
  onMeta: (metadata: any) => void;
  onComplete?: () => void;
  onError?: (err: Error) => void;
}) {
  try {
    const res = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        message,
        channel_id: channelId,
        session_id: sessionId,
        latitude,
        longitude,
        demographics,
        language
      }),
    });

    if (!res.ok || !res.body) {
      throw new Error(`Streaming failed: ${res.statusText}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith('data:')) continue;
        const dataStr = trimmed.slice(5).trim();
        if (dataStr === '[DONE]') {
          onComplete?.();
          return;
        }

        try {
          const parsed = JSON.parse(dataStr);
          if (parsed.type === 'token' && parsed.content) {
            onToken(parsed.content);
          } else if (parsed.type === 'meta') {
            onMeta(parsed);
          }
        } catch (e) {
          // ignore non-json line
        }
      }
    }

    onComplete?.();
  } catch (err: any) {
    console.error('Error in streamChatMessage:', err);
    onError?.(err);
  }
}


