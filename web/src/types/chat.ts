export type ChannelId = 'triage' | 'labs' | 'cardio' | 'derm' | 'nutri';

export type FilterCategory = 'all' | 'unread' | 'triage' | 'labs' | 'specialists';

export interface SpecialistReferralCard {
  targetChannelId: ChannelId;
  specialistName: string;
  specialtyBadge: string;
  avatarColor: string;
  description: string;
  promptPreset?: string;
  buttonText?: string;
}

export interface VitalsSummaryItem {
  label: string;
  value: string;
  status?: 'normal' | 'warning' | 'alert';
  clinical_note?: string;
  citation?: string;
}

export interface RecommendedHospital {
  name: string;
  zone: string;
  specialties: string[];
  distance: number;
  phone: string;
  icu_tier?: string;
  emergency_24x7?: boolean;
  address?: string;
}

export interface Message {
  id: string;
  sender: 'user' | 'bot' | 'system';
  text: string;
  timestamp: string; // e.g. "17:22"
  createdAt: number;  // epoch timestamp for ordering
  status?: 'sending' | 'sent' | 'delivered' | 'read';
  referralCard?: SpecialistReferralCard;
  vitalsSummary?: VitalsSummaryItem[];
  recommendedHospitals?: RecommendedHospital[];
  formulaCitation?: string;
  clinicalAlert?: boolean;
  is_emergency?: boolean;
  language?: 'en' | 'hi';
  quickReplies?: string[];
  isStreaming?: boolean;
  quotedMessage?: {
    id: string;
    sender: 'user' | 'bot';
    text: string;
  };
}

export interface SpecialistChannel {
  id: ChannelId;
  name: string;
  roleBadge: string; // "[Triage]", "[Labs]", "[Vitals]", "[Derm]", "[Diet]"
  category: 'triage' | 'labs' | 'specialists';
  avatarColor: string;
  avatarBgLight: string;
  avatarBgDark: string;
  avatarIconName: 'Stethoscope' | 'FlaskConical' | 'Activity' | 'Sparkles' | 'Salad';
  isPinned: boolean;
  unreadCount: number;
  isTyping: boolean;
  draftText: string;
  systemPrompt: string;
  quickPrompts: string[];
  composerPlaceholder: string;
  statusSubtitle: string;
  infoBio: string;
  credentials: string;
  messages: Message[];
  lastMessageTimestamp: number;
}

export type SpecialistStateStore = Record<ChannelId, SpecialistChannel>;
