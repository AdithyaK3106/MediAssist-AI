'use client';

import React from 'react';
import { SpecialistReferralCard as ReferralCardType, ChannelId } from '@/types/chat';
import { MessageSquare, ArrowRight, ShieldCheck } from 'lucide-react';
import { motion } from 'framer-motion';

interface Props {
  card: ReferralCardType;
  onSwitchSpecialist: (targetId: ChannelId, presetText?: string) => void;
}

export const SpecialistReferralCard: React.FC<Props> = ({
  card,
  onSwitchSpecialist
}) => {
  return (
    <div
      className="mt-2.5 mb-1 rounded-lg border overflow-hidden select-none transition-all shadow-sm"
      style={{
        backgroundColor: 'var(--bubble-quoted)',
        borderColor: 'var(--border-subtle)'
      }}
    >
      {/* Top Banner / Clinical Referral Label */}
      <div className="px-3 py-1.5 flex items-center justify-between border-b text-[11px] font-semibold text-[var(--text-secondary)]"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <span className="flex items-center gap-1 text-[#00a884]">
          <ShieldCheck size={13} />
          SPECIALIST CLINICAL REFERRAL
        </span>
        <span className="text-[10px] px-1.5 py-0.5 rounded bg-[rgba(0,168,132,0.12)] text-[#00a884]">
          {card.specialtyBadge}
        </span>
      </div>

      {/* Specialist Contact Row Preview */}
      <div className="p-3 flex items-center gap-3">
        {/* Circular Avatar */}
        <div
          className="w-11 h-11 rounded-full flex items-center justify-center shrink-0 text-white font-bold text-sm shadow-sm"
          style={{ backgroundColor: card.avatarColor }}
        >
          {card.specialistName.slice(0, 2).toUpperCase()}
        </div>

        {/* Info */}
        <div className="flex-1 min-w-0">
          <h4 className="text-[14px] font-semibold text-[var(--text-primary)] truncate">
            {card.specialistName}
          </h4>
          <p className="text-[12px] text-[var(--text-secondary)] line-clamp-2 mt-0.5 leading-snug">
            {card.description}
          </p>
        </div>
      </div>

      {/* WhatsApp-Style Contact Action Footer */}
      <motion.button
        whileHover={{ backgroundColor: 'rgba(0, 168, 132, 0.08)' }}
        whileTap={{ scale: 0.98 }}
        onClick={() => onSwitchSpecialist(card.targetChannelId, card.promptPreset)}
        className="w-full py-2.5 px-3 border-t flex items-center justify-center gap-2 text-[13px] font-semibold text-[#00a884] transition-colors"
        style={{ borderColor: 'var(--border-subtle)' }}
      >
        <MessageSquare size={16} />
        <span>{card.buttonText || `Message ${card.specialistName}`}</span>
        <ArrowRight size={14} className="ml-0.5" />
      </motion.button>
    </div>
  );
};
