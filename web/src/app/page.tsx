'use client';

import React, { useState, useRef, useEffect, useCallback } from 'react';
import {
  ChannelId,
  SpecialistStateStore,
  SpecialistChannel,
  Message
} from '@/types/chat';
import { INITIAL_SPECIALISTS } from '@/data/specialists';
import { BANGALORE_ZONES, BangaloreZone } from '@/data/bangaloreZones';
import { sendChatMessage, streamChatMessage, uploadLabReport } from '@/utils/apiClient';
import { NavRail } from '@/components/navigation/NavRail';
import { ChannelSidebar } from '@/components/sidebar/ChannelSidebar';
import { ChatStage } from '@/components/chat/ChatStage';
import { SpecialistDrawer } from '@/components/chat/SpecialistDrawer';

export default function WhatsAppMedicalApp() {
  // ── Normalized Multi-Channel State Store ───────────────────────────────
  const [channels, setChannels] = useState<SpecialistStateStore>(INITIAL_SPECIALISTS);
  const [activeChannelId, setActiveChannelId] = useState<ChannelId>('triage');
  const [activeNavTab, setActiveNavTab] = useState<string>('chats');
  const [isDrawerOpen, setIsDrawerOpen] = useState<boolean>(false);
  const [currentZone, setCurrentZone] = useState<BangaloreZone>(BANGALORE_ZONES[0]);
  const [language, setLanguage] = useState<'en' | 'hi'>('en');

  // Active channel reference
  const activeChannel = channels[activeChannelId];

  // Hydrate channels & language preference from localStorage on initial client mount
  useEffect(() => {
    try {
      const saved = localStorage.getItem('mediassist_channels_v2');
      if (saved) {
        const parsed = JSON.parse(saved);
        if (parsed && typeof parsed === 'object' && parsed.triage) {
          setChannels(parsed);
        }
      }
      const savedLang = localStorage.getItem('mediassist_lang');
      if (savedLang === 'hi' || savedLang === 'en') {
        setLanguage(savedLang);
      }
    } catch (e) {
      console.warn('Could not restore chat channels or language from localStorage:', e);
    }
  }, []);

  const handleToggleLanguage = useCallback((newLang: 'en' | 'hi') => {
    setLanguage(newLang);
    try {
      localStorage.setItem('mediassist_lang', newLang);
    } catch (e) {
      console.warn('Could not save language preference to localStorage:', e);
    }
  }, []);

  // Persist channels to localStorage on state changes
  useEffect(() => {
    try {
      localStorage.setItem('mediassist_channels_v2', JSON.stringify(channels));
    } catch (e) {
      console.warn('Could not save chat channels to localStorage:', e);
    }
  }, [channels]);

  // Ref to track the current activeChannelId inside asynchronous reply handlers
  const activeChannelIdRef = useRef<ChannelId>(activeChannelId);
  useEffect(() => {
    activeChannelIdRef.current = activeChannelId;
  }, [activeChannelId]);

  // Compute total unread count across all channels for nav rail badge
  const totalUnreadCount = Object.values(channels).reduce(
    (acc, ch) => acc + ch.unreadCount,
    0
  );

  // ── Channel Switching with Per-Channel Drafts & Unread Dismissal ────────
  const handleSelectChannel = useCallback(
    (newChannelId: ChannelId, presetDraft?: string) => {
      if (newChannelId === activeChannelId) return;

      setChannels((prev) => {
        const updated = { ...prev };

        // 1. Clear unread count on the newly selected channel (triggers scale(0) exit animation)
        const targetChannel = updated[newChannelId];
        updated[newChannelId] = {
          ...targetChannel,
          unreadCount: 0,
          draftText: presetDraft !== undefined ? presetDraft : targetChannel.draftText
        };

        return updated;
      });

      // 2. Set active channel immediately (0ms network delay)
      setActiveChannelId(newChannelId);
    },
    [activeChannelId]
  );

  // ── Per-Channel Draft Handler ──────────────────────────────────────────
  const handleDraftChange = useCallback(
    (newText: string) => {
      setChannels((prev) => ({
        ...prev,
        [activeChannelId]: {
          ...prev[activeChannelId],
          draftText: newText
        }
      }));
    },
    [activeChannelId]
  );

  // ── Send Message & Asynchronous Backend Bot Generation with SSE Streaming ─
  const handleSendMessage = useCallback(
    (text: string) => {
      const channelId = activeChannelId;
      const now = Date.now();
      const timeStr = new Date(now).toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
        hour12: false
      });

      const userMessage: Message = {
        id: `msg-${channelId}-${now}`,
        sender: 'user',
        text,
        timestamp: timeStr,
        createdAt: now,
        status: 'read',
        language
      };

      const botMessageId = `bot-${channelId}-${now + 1}`;

      // 1. Append user message, update lastMessageTimestamp, set isTyping = true, clear draft
      setChannels((prev) => {
        const ch = prev[channelId];
        return {
          ...prev,
          [channelId]: {
            ...ch,
            messages: [...ch.messages, userMessage],
            lastMessageTimestamp: now,
            isTyping: true,
            draftText: ''
          }
        };
      });

      // 2. Stream response from backend
      streamChatMessage({
        channelId,
        message: text,
        sessionId: 'mediassist_client_user',
        latitude: currentZone.lat,
        longitude: currentZone.lon,
        language,
        onToken: (token: string) => {
          const streamTime = Date.now();
          const streamTimeStr = new Date(streamTime).toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
            hour12: false
          });

          setChannels((prev) => {
            const ch = prev[channelId];
            if (!ch) return prev;
            const isCurrentlyInactive = activeChannelIdRef.current !== channelId;
            const exists = ch.messages.some((m) => m.id === botMessageId);

            if (!exists) {
              const newBotMessage: Message = {
                id: botMessageId,
                sender: 'bot',
                text: token,
                timestamp: streamTimeStr,
                createdAt: streamTime,
                status: 'read',
                isStreaming: true,
                language
              };
              return {
                ...prev,
                [channelId]: {
                  ...ch,
                  messages: [...ch.messages, newBotMessage],
                  isTyping: false,
                  lastMessageTimestamp: streamTime,
                  unreadCount: isCurrentlyInactive ? ch.unreadCount + 1 : 0
                }
              };
            }

            const updatedMessages = ch.messages.map((msg) =>
              msg.id === botMessageId
                ? { ...msg, text: msg.text + token }
                : msg
            );

            return {
              ...prev,
              [channelId]: {
                ...ch,
                messages: updatedMessages,
                isTyping: false,
                lastMessageTimestamp: streamTime
              }
            };
          });
        },
        onMeta: (meta: any) => {
          setChannels((prev) => {
            const ch = prev[channelId];
            if (!ch) return prev;
            const updatedMessages = ch.messages.map((msg) => {
              if (msg.id === botMessageId) {
                const isEmergency = Boolean(
                  meta.is_emergency || meta.status === 'EMERGENCY_OVERRIDE'
                );
                return {
                  ...msg,
                  isStreaming: false,
                  referralCard: meta.referral_card || undefined,
                  vitalsSummary: meta.vitals_summary || undefined,
                  recommendedHospitals: meta.recommended_hospitals || undefined,
                  formulaCitation: meta.citation || undefined,
                  quickReplies: meta.quick_replies || undefined,
                  clinicalAlert: isEmergency,
                  is_emergency: isEmergency,
                  language: meta.language || language
                };
              }
              return msg;
            });

            return {
              ...prev,
              [channelId]: {
                ...ch,
                messages: updatedMessages,
                isTyping: false
              }
            };
          });
        },
        onComplete: () => {
          setChannels((prev) => {
            const ch = prev[channelId];
            if (!ch) return prev;
            const updatedMessages = ch.messages.map((msg) =>
              msg.id === botMessageId && msg.isStreaming
                ? { ...msg, isStreaming: false }
                : msg
            );
            return {
              ...prev,
              [channelId]: {
                ...ch,
                messages: updatedMessages,
                isTyping: false
              }
            };
          });
        },
        onError: (error: Error) => {
          console.error('Failed to communicate with chat backend stream:', error);
          setChannels((prev) => {
            const ch = prev[channelId];
            if (!ch) return prev;
            const exists = ch.messages.some((m) => m.id === botMessageId);

            if (exists) {
              return {
                ...prev,
                [channelId]: {
                  ...ch,
                  isTyping: false,
                  messages: ch.messages.map((m) =>
                    m.id === botMessageId ? { ...m, isStreaming: false } : m
                  )
                }
              };
            }

            const replyTime = Date.now();
            const replyTimeStr = new Date(replyTime).toLocaleTimeString([], {
              hour: '2-digit',
              minute: '2-digit',
              hour12: false
            });

            const errorBotMessage: Message = {
              id: botMessageId,
              sender: 'bot',
              text:
                language === 'hi'
                  ? 'क्लिनिकल मूल्यांकन दर्ज किया गया (ऑफ़लाइन फ़ॉलबैक मोड)।'
                  : 'Understood. Clinical assessment logged (offline fallback mode).',
              timestamp: replyTimeStr,
              createdAt: replyTime,
              status: 'read',
              isStreaming: false,
              language
            };

            return {
              ...prev,
              [channelId]: {
                ...ch,
                messages: [...ch.messages, errorBotMessage],
                isTyping: false,
                lastMessageTimestamp: replyTime
              }
            };
          });
        }
      });
    },
    [activeChannelId, currentZone, language]
  );

  // ── Upload & Analyze Lab Report (PDF / Image) ──────────────────────────
  const handleUploadFile = useCallback(
    async (file: File) => {
      // Direct lab reports to PathoLab AI channel
      const targetChannelId: ChannelId =
        file.name.toLowerCase().endsWith('.pdf') || activeChannelId === 'labs'
          ? 'labs'
          : activeChannelId;

      if (targetChannelId !== activeChannelId) {
        setActiveChannelId(targetChannelId);
      }

      const now = Date.now();
      const timeStr = new Date(now).toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
        hour12: false
      });

      const userMessage: Message = {
        id: `msg-file-${now}`,
        sender: 'user',
        text: `📄 Uploaded Lab Document: [${file.name}] (${(file.size / 1024).toFixed(1)} KB)`,
        timestamp: timeStr,
        createdAt: now,
        status: 'read'
      };

      setChannels((prev) => {
        const ch = prev[targetChannelId];
        return {
          ...prev,
          [targetChannelId]: {
            ...ch,
            messages: [...ch.messages, userMessage],
            lastMessageTimestamp: now,
            isTyping: true,
            unreadCount: 0
          }
        };
      });

      try {
        const res = await uploadLabReport({
          file,
          sessionId: 'mediassist_client_user',
          latitude: currentZone.lat,
          longitude: currentZone.lon
        });

        const replyTime = Date.now();
        const replyTimeStr = new Date(replyTime).toLocaleTimeString([], {
          hour: '2-digit',
          minute: '2-digit',
          hour12: false
        });

        const botMessage: Message = {
          id: `bot-lab-${replyTime}`,
          sender: 'bot',
          text: res.message || 'Report analyzed.',
          timestamp: replyTimeStr,
          createdAt: replyTime,
          status: 'read',
          vitalsSummary: res.vitals_summary || undefined,
          recommendedHospitals: res.recommended_hospitals || undefined,
          formulaCitation: res.citation || undefined,
          quickReplies: [
            'WHO Dengue Platelet Thresholds',
            'CLSI Reference Leukocytes',
            'Miller ESR Formula'
          ],
          clinicalAlert: res.is_emergency
        };

        setChannels((prev) => {
          const ch = prev[targetChannelId];
          const isCurrentlyInactive = activeChannelIdRef.current !== targetChannelId;
          return {
            ...prev,
            [targetChannelId]: {
              ...ch,
              messages: [...ch.messages, botMessage],
              isTyping: false,
              lastMessageTimestamp: replyTime,
              unreadCount: isCurrentlyInactive ? ch.unreadCount + 1 : 0
            }
          };
        });
      } catch (err) {
        console.error('Failed to upload and analyze lab report:', err);
        setChannels((prev) => ({
          ...prev,
          [targetChannelId]: {
            ...prev[targetChannelId],
            isTyping: false
          }
        }));
      }
    },
    [activeChannelId, currentZone]
  );

  // ── Clear Active Channel Chat ──────────────────────────────────────────
  const handleClearChat = useCallback(() => {
    setChannels((prev) => ({
      ...prev,
      [activeChannelId]: {
        ...prev[activeChannelId],
        messages: []
      }
    }));
  }, [activeChannelId]);

  return (
    <div className="relative w-screen h-screen overflow-hidden bg-[var(--bg-app-backdrop)] flex items-center justify-center">
      {/* 127px Top Emerald Stripe on Large Desktops (>1440px) */}
      <div
        className="hidden 2xl:block absolute top-0 left-0 right-0 h-[127px] z-0 theme-surface"
        style={{ backgroundColor: 'var(--bg-app-stripe)' }}
      />

      {/* Main WhatsApp App Frame */}
      {/* Desktop Locked 3-Pane Viewport Container */}
      <div className="relative z-10 w-full h-full 2xl:max-w-[1600px] 2xl:h-[calc(100vh-38px)] 2xl:my-[19px] 2xl:rounded-none 2xl:shadow-2xl flex overflow-hidden border border-transparent 2xl:border-[var(--border-subtle)]">
        {/* Pane 1: Far-Left Navigation Rail (60px fixed) */}
        <NavRail
          totalUnreadCount={totalUnreadCount}
          activeNavTab={activeNavTab}
          setActiveNavTab={setActiveNavTab}
          language={language}
          onToggleLanguage={handleToggleLanguage}
          onOpenDirectory={() => setIsDrawerOpen(true)}
          onOpenStarred={() => {
            // Switch to triage and show quick starter
            handleSelectChannel('triage', 'Summary of all recent clinical consultations');
          }}
        />

        {/* Pane 2: Specialist Channel Sidebar (30% width, min 340px, max 420px) */}
        <ChannelSidebar
          channels={channels}
          activeChannelId={activeChannelId}
          onSelectChannel={handleSelectChannel}
          onNewConsultation={() => {
            handleSelectChannel('triage');
            setIsDrawerOpen(false);
          }}
          onOpenMenu={() => setIsDrawerOpen(!isDrawerOpen)}
        />

        {/* Pane 3: Active Chat Stage (flex-1, min 500px) */}
        <ChatStage
          channel={activeChannel}
          draftText={activeChannel.draftText}
          onDraftChange={handleDraftChange}
          onSendMessage={handleSendMessage}
          onUploadFile={handleUploadFile}
          currentZone={currentZone}
          onSelectZone={setCurrentZone}
          language={language}
          onToggleLanguage={handleToggleLanguage}
          onSwitchSpecialist={(targetId, presetText) => {
            handleSelectChannel(targetId, presetText);
          }}
          onToggleDrawer={() => setIsDrawerOpen(!isDrawerOpen)}
          onClearChat={handleClearChat}
        />

        {/* Pane 4: Optional Context Drawer (380px Slide-Over) */}
        <SpecialistDrawer
          channel={activeChannel}
          isOpen={isDrawerOpen}
          onClose={() => setIsDrawerOpen(false)}
          onSwitchSpecialist={(id) => {
            handleSelectChannel(id);
            setIsDrawerOpen(false);
          }}
        />
      </div>
    </div>
  );
}
