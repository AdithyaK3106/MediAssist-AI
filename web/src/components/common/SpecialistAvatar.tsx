import React from 'react';
import {
  Stethoscope,
  FlaskConical,
  Pill,
  Sparkles,
  Activity,
  Salad
} from 'lucide-react';
import { SpecialistChannel } from '@/types/chat';

interface SpecialistAvatarProps {
  specialist: Pick<SpecialistChannel, 'avatarColor' | 'avatarBgLight' | 'avatarBgDark' | 'avatarIconName' | 'name'>;
  size?: number; // default 49
  showOnlineDot?: boolean;
  borderMatchColor?: string; // row or header background
  className?: string;
}

export const SpecialistAvatar: React.FC<SpecialistAvatarProps> = ({
  specialist,
  size = 49,
  showOnlineDot = true,
  borderMatchColor = 'var(--bg-sidebar)',
  className = ''
}) => {
  const getIcon = (iconName: string, iconSize: number) => {
    const props = { size: iconSize, color: specialist.avatarColor, strokeWidth: 2.2 };
    switch (iconName) {
      case 'Stethoscope':
        return <Stethoscope {...props} />;
      case 'FlaskConical':
        return <FlaskConical {...props} />;
      case 'Pill':
        return <Pill {...props} />;
      case 'Sparkles':
        return <Sparkles {...props} />;
      case 'Activity':
        return <Activity {...props} />;
      case 'Salad':
        return <Salad {...props} />;
      default:
        return <Stethoscope {...props} />;
    }
  };

  const iconSize = Math.round(size * 0.48);

  return (
    <div
      className={`relative inline-flex items-center justify-center rounded-full shrink-0 select-none ${className}`}
      style={{
        width: `${size}px`,
        height: `${size}px`,
        backgroundColor: `${specialist.avatarColor}1A`, // 10% opacity fill
        border: `2px solid ${specialist.avatarColor}55`, // subtle accent ring
      }}
      title={specialist.name}
    >
      {getIcon(specialist.avatarIconName, iconSize)}

      {showOnlineDot && (
        <span
          className="absolute bottom-0 right-0 rounded-full bg-[#00a884]"
          style={{
            width: size >= 45 ? '11px' : '9px',
            height: size >= 45 ? '11px' : '9px',
            border: `2px solid ${borderMatchColor}`
          }}
        />
      )}
    </div>
  );
};
